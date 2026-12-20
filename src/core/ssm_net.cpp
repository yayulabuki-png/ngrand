#include "ssm_net.h"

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
}

void SsmNet::beginFrame(const float* u88) {
    std::memcpy(u_.get(), u88, sizeof(float) * kKeys);
    if (kernel_ == Kernel::AVX2FMA3)
        frameInputAVX2FMA3(model_->layers[0], u_.get(), bu0Re_.get(), bu0Im_.get());
    else
        frameInputScalar(model_->layers[0], u_.get(), bu0Re_.get(), bu0Im_.get());
}

void SsmNet::run(int n, int head, float* out) {
    const Model& m = *model_;
    // Scratch arrays are sized for kMaxChunk rows. A complete Piano-SSM frame is
    // much longer (1,000..1,764 samples), so process it in bounded pieces while
    // preserving each layer's recurrent state across pieces.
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
            a.buRe0 = bu0Re_.get();
            a.buIm0 = bu0Im_.get();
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
            out[offset + t] = kernel_ == Kernel::AVX2FMA3 ? headDotAVX2FMA3(row, w, b) : headDotScalar(row, w, b);
        }
        offset += chunk;
    }
}

}  // namespace pssm
