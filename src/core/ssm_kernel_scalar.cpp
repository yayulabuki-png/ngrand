// Scalar double-precision reference implementation of one Piano-SSM layer (compiled WITHOUT AVX2).
#include <cmath>

#include "ssm_kernels.h"

namespace pssm {

void frameInputScalar(const LayerWeights& w, const float* u, float* buRe, float* buIm) {
    const int P = w.P;
    for (int p = 0; p < P; ++p) {
        const int tile = p >> 3, lane = p & 7;
        double ar = w.bBiasRe[p], ai = w.bBiasIm[p];
        for (int k = 0; k < w.dInPad; ++k) {
            const size_t idx = (size_t(tile) * w.dInPad + k) * 8 + lane;
            ar += double(w.Bre[idx]) * u[k];
            ai += double(w.Bim[idx]) * u[k];
        }
        buRe[p] = static_cast<float>(ar);
        buIm[p] = static_cast<float>(ai);
    }
}

void ssmLayerScalar(const LayerArgs& a) {
    const LayerWeights& w = *a.w;
    const int P = w.P, T = a.T;
    const double invSqrt2 = 0.70710678118654752440;
    for (int t = 0; t < T; ++t) {
        for (int p = 0; p < P; ++p) {
            double bur, bui;
            if (!a.U) {
                const size_t inputIndex = size_t(t) * static_cast<size_t>(a.bu0Stride) +
                                          static_cast<size_t>(p);
                bur = a.buRe0[inputIndex];
                bui = a.buIm0[inputIndex];
            } else {
                const int tile = p >> 3, lane = p & 7;
                bur = w.bBiasRe[p];
                bui = w.bBiasIm[p];
                const float* u = a.U + size_t(t) * w.dInPad;
                for (int k = 0; k < w.dInPad; ++k) {
                    const size_t idx = (size_t(tile) * w.dInPad + k) * 8 + lane;
                    bur += double(w.Bre[idx]) * u[k];
                    bui += double(w.Bim[idx]) * u[k];
                }
            }
            const double lr = w.lamRe[p], li = w.lamIm[p];
            const double xr = a.xreD[p], xi = a.ximD[p];
            const double nr = lr * xr - li * xi + bur;
            const double ni = lr * xi + li * xr + bui;
            a.xreD[p] = nr;
            a.ximD[p] = ni;
            a.Xre[size_t(t) * P + p] = static_cast<float>(nr);
            a.Xim[size_t(t) * P + p] = static_cast<float>(ni);
        }
        // projection: Re(C x) + c, activation, skip, 1/sqrt(2)
        for (int o = 0; o < w.dOutPad; ++o) {
            double y = w.cBiasRe[o];
            const float* cr = w.Cre + size_t(o) * P;
            const float* ci = w.CimNeg + size_t(o) * P;
            for (int p = 0; p < P; ++p)
                y += double(cr[p]) * a.xreD[p] + double(ci[p]) * a.ximD[p];
            double s = 0.0;
            if (w.hasSkip) {
                const float* u = a.U + size_t(t) * w.dInPad;
                const float* sw = w.skip + size_t(o) * w.dInPad;
                for (int k = 0; k < w.dInPad; ++k) s += double(sw[k]) * u[k];
            }
            a.H[size_t(t) * w.dOutPad + o] = static_cast<float>((std::tanh(y) + s) * invSqrt2);
        }
    }
}

float headDotScalar(const float* h, const float* w, float b) {
    // headPad = pad8(20) == 24; last-layer dOutPad is always 24 after conversion
    double acc = b;
    for (int k = 0; k < 24; ++k) acc += double(h[k]) * w[k];
    return static_cast<float>(acc);
}

}  // namespace pssm
