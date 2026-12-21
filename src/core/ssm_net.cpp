#include "ssm_net.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "cpu_features.h"

namespace pssm {

const char* kernelName(Kernel k) { return k == Kernel::AVX2FMA3 ? "AVX2+FMA3" : "Scalar"; }

bool SsmNet::init(const Model* model, Kernel kernel) {
    if (!model || model->nLayers != kMaxLayers) return false;
    if (kernel == Kernel::AVX2FMA3 && !cpuFeatures().usable()) return false;
    model_ = model;
    kernel_ = kernel;
    const size_t P = static_cast<size_t>(model->stateSize);
    for (int l = 0; l < kMaxLayers; ++l) {
        xre_[l] = makeAligned<float>(P);
        xim_[l] = makeAligned<float>(P);
        xreD_[l] = makeAligned<double>(P);
        ximD_[l] = makeAligned<double>(P);
        H_[l] = makeAligned<float>(size_t(kMaxChunk) * model->layers[l].dOutPad);
    }
    scrBuRe_ = makeAligned<float>(size_t(kMaxChunk) * P);
    scrBuIm_ = makeAligned<float>(size_t(kMaxChunk) * P);
    Xre_ = makeAligned<float>(size_t(kMaxChunk) * P);
    Xim_ = makeAligned<float>(size_t(kMaxChunk) * P);
    int maxOutPad = 0;
    for (int l = 0; l < kMaxLayers; ++l)
        if (model->layers[l].dOutPad > maxOutPad) maxOutPad = model->layers[l].dOutPad;
    S_ = makeAligned<float>(size_t(kMaxChunk) * static_cast<size_t>(maxOutPad));
    bu0Re_ = makeAligned<float>(P);
    bu0Im_ = makeAligned<float>(P);
    bu0SequenceRe_ = makeAligned<float>(size_t(kMaxChunk) * P);
    bu0SequenceIm_ = makeAligned<float>(size_t(kMaxChunk) * P);
    u_ = makeAligned<float>(96);
    return true;
}

void SsmNet::reset() {
    if (!model_) return;
    const size_t P = static_cast<size_t>(model_->stateSize);
    for (int l = 0; l < kMaxLayers; ++l) {
        std::memset(xre_[l].get(), 0, P * sizeof(float));
        std::memset(xim_[l].get(), 0, P * sizeof(float));
        std::memset(xreD_[l].get(), 0, P * sizeof(double));
        std::memset(ximD_[l].get(), 0, P * sizeof(double));
    }
    std::fill_n(idleFeatures_, 24, 0.0f);
}


void SsmNet::resetToZeroInputSteadyState() {
    reset();
    if (!model_) return;

    // Trained input/output biases make zero MIDI a non-zero forcing function. Start each
    // layer at its fixed point for zero MIDI, rather than exciting the slow recurrent poles
    // from an artificial all-zero state when the instrument opens.
    float input[96] = {};
    float output[96] = {};
    constexpr float invSqrt2f = 0.70710678118654752440f;
    constexpr double invSqrt2d = 0.70710678118654752440;

    for (int l = 0; l < model_->nLayers; ++l) {
        const LayerWeights& w = model_->layers[l];

        for (int p = 0; p < w.P; ++p) {
            const int tile = p >> 3;
            const int lane = p & 7;

            if (kernel_ == Kernel::Scalar) {
                double br = static_cast<double>(w.bBiasRe[p]);
                double bi = static_cast<double>(w.bBiasIm[p]);
                for (int k = 0; k < w.dInPad; ++k) {
                    const size_t idx = (size_t(tile) * w.dInPad + k) * 8 + lane;
                    br += static_cast<double>(w.Bre[idx]) * static_cast<double>(input[k]);
                    bi += static_cast<double>(w.Bim[idx]) * static_cast<double>(input[k]);
                }
                const double a = 1.0 - static_cast<double>(w.lamRe[p]);
                const double li = static_cast<double>(w.lamIm[p]);
                const double den = a * a + li * li;
                const double xr = den > 0.0 ? (a * br - li * bi) / den : 0.0;
                const double xi = den > 0.0 ? (li * br + a * bi) / den : 0.0;
                xreD_[l][p] = xr;
                ximD_[l][p] = xi;
                xre_[l][p] = static_cast<float>(xr);
                xim_[l][p] = static_cast<float>(xi);
            } else {
                float br = w.bBiasRe[p];
                float bi = w.bBiasIm[p];
                for (int k = 0; k < w.dInPad; ++k) {
                    const size_t idx = (size_t(tile) * w.dInPad + k) * 8 + lane;
                    br = std::fma(w.Bre[idx], input[k], br);
                    bi = std::fma(w.Bim[idx], input[k], bi);
                }
                const float a = 1.0f - w.lamRe[p];
                const float li = w.lamIm[p];
                const float den = a * a + li * li;
                const float xr = den > 0.0f ? (a * br - li * bi) / den : 0.0f;
                const float xi = den > 0.0f ? (li * br + a * bi) / den : 0.0f;
                xre_[l][p] = xr;
                xim_[l][p] = xi;
                xreD_[l][p] = static_cast<double>(xr);
                ximD_[l][p] = static_cast<double>(xi);
            }
        }

        // Evaluate the steady output of this layer. Padded lanes remain zero.
        for (int o = 0; o < w.dOutPad; ++o) {
            if (kernel_ == Kernel::Scalar) {
                double y = static_cast<double>(w.cBiasRe[o]);
                const float* cr = w.Cre + size_t(o) * w.P;
                const float* ci = w.CimNeg + size_t(o) * w.P;
                for (int p = 0; p < w.P; ++p)
                    y += static_cast<double>(cr[p]) * xreD_[l][p] +
                         static_cast<double>(ci[p]) * ximD_[l][p];

                double skip = 0.0;
                if (w.hasSkip) {
                    const float* sw = w.skip + size_t(o) * w.dInPad;
                    for (int k = 0; k < w.dInPad; ++k)
                        skip += static_cast<double>(sw[k]) * static_cast<double>(input[k]);
                }
                output[o] = static_cast<float>((std::tanh(y) + skip) * invSqrt2d);
            } else {
                float y = w.cBiasRe[o];
                const float* cr = w.Cre + size_t(o) * w.P;
                const float* ci = w.CimNeg + size_t(o) * w.P;
                for (int p = 0; p < w.P; ++p) {
                    y = std::fma(cr[p], xre_[l][p], y);
                    y = std::fma(ci[p], xim_[l][p], y);
                }

                float skip = 0.0f;
                if (w.hasSkip) {
                    const float* sw = w.skip + size_t(o) * w.dInPad;
                    for (int k = 0; k < w.dInPad; ++k)
                        skip = std::fma(sw[k], input[k], skip);
                }
                output[o] = (std::tanh(y) + skip) * invSqrt2f;
            }
        }

        std::copy_n(output, w.dOutPad, input);
        std::fill(output, output + 96, 0.0f);
    }

    std::copy_n(input, 24, idleFeatures_);
}

float SsmNet::zeroInputOutput(int head) const noexcept {
    if (!model_ || head < 0 || head >= model_->nHeads) return 0.0f;
    const float* w = model_->headW + size_t(head) * model_->headPad;
    const float b = model_->headB[head];
    return kernel_ == Kernel::AVX2FMA3
        ? headDotAVX2FMA3(idleFeatures_, w, b)
        : headDotScalar(idleFeatures_, w, b);
}

void SsmNet::beginFrame(const float* u88) {
    std::memcpy(u_.get(), u88, sizeof(float) * kKeys);
    if (kernel_ == Kernel::AVX2FMA3)
        frameInputAVX2FMA3(model_->layers[0], u_.get(), bu0Re_.get(), bu0Im_.get());
    else
        frameInputScalar(model_->layers[0], u_.get(), bu0Re_.get(), bu0Im_.get());
}

void SsmNet::appendFrameSamples(int destinationOffset, int numSamples) {
    if (!model_ || destinationOffset < 0 || numSamples <= 0 ||
        destinationOffset + numSamples > kMaxChunk)
        return;

    const size_t P = static_cast<size_t>(model_->stateSize);
    for (int i = 0; i < numSamples; ++i) {
        const size_t row = static_cast<size_t>(destinationOffset + i) * P;
        std::memcpy(bu0SequenceRe_.get() + row, bu0Re_.get(), P * sizeof(float));
        std::memcpy(bu0SequenceIm_.get() + row, bu0Im_.get(), P * sizeof(float));
    }
}

void SsmNet::run(int n, int head, float* out) {
    runInternal(n, head, out, false);
}

void SsmNet::runBuffered(int n, int head, float* out) {
    // Synth submits at most kMaxChunk samples per batch.
    if (n <= 0 || n > kMaxChunk)
        return;
    runInternal(n, head, out, true);
}

void SsmNet::runInternal(int n, int head, float* out, bool useFrameInputSequence) {
    if (!model_ || !out || n <= 0 || head < 0 || head >= model_->nHeads)
        return;
    const Model& m = *model_;
    const size_t P = static_cast<size_t>(m.stateSize);

    // Scratch arrays are bounded to kMaxChunk rows. The buffered path lets one kernel
    // invocation cross MIDI-frame boundaries while retaining each frame's exact input.
    for (int offset = 0; offset < n;) {
        int chunk = n - offset;
        if (chunk > kMaxChunk) chunk = kMaxChunk;

        for (int l = 0; l < m.nLayers; ++l) {
            LayerArgs a;
            a.w = &m.layers[l];
            a.xre = xre_[l].get();
            a.xim = xim_[l].get();
            a.xreD = xreD_[l].get();
            a.ximD = ximD_[l].get();
            a.U = l == 0 ? nullptr : H_[l - 1].get();
            if (useFrameInputSequence) {
                const size_t rowOffset = static_cast<size_t>(offset) * P;
                a.buRe0 = bu0SequenceRe_.get() + rowOffset;
                a.buIm0 = bu0SequenceIm_.get() + rowOffset;
                a.bu0Stride = static_cast<int>(P);
            } else {
                a.buRe0 = bu0Re_.get();
                a.buIm0 = bu0Im_.get();
                a.bu0Stride = 0;
            }
            a.scrBuRe = scrBuRe_.get();
            a.scrBuIm = scrBuIm_.get();
            a.Xre = Xre_.get();
            a.Xim = Xim_.get();
            a.S = S_.get();
            a.H = H_[l].get();
            a.T = chunk;
            if (kernel_ == Kernel::AVX2FMA3)
                ssmComplexUpdateScanAVX2FMA3(a);
            else
                ssmLayerScalar(a);
        }

        const LayerWeights& last = m.layers[m.nLayers - 1];
        const float* w = m.headW + size_t(head) * m.headPad;
        const float b = m.headB[head];
        const float* h = H_[m.nLayers - 1].get();
        for (int t = 0; t < chunk; ++t) {
            const float* row = h + size_t(t) * last.dOutPad;
            out[offset + t] = kernel_ == Kernel::AVX2FMA3
                ? headDotAVX2FMA3(row, w, b)
                : headDotScalar(row, w, b);
        }
        offset += chunk;
    }
}

}  // namespace pssm
