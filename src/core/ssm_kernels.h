#pragma once
#include <cstdint>

#include "ssm_model.h"

namespace pssm {

// Arguments shared by the scalar reference and the AVX2/FMA3 kernel for one SSM layer over a block of
// T <= kMaxChunk consecutive audio samples.
struct LayerArgs {
    const LayerWeights* w = nullptr;
    // recurrent state (complex, split re/im). The scalar reference uses the double arrays, AVX2 the float ones.
    float* xre = nullptr;
    float* xim = nullptr;
    double* xreD = nullptr;
    double* ximD = nullptr;
    const float* U = nullptr;      // input rows [Trows][dInPad]; null for layer 0 (constant input over the frame)
    const float* buRe0 = nullptr;  // layer 0: B*u+b, shared [P] or per-sample [Trows][P]
    const float* buIm0 = nullptr;
    int bu0Stride = 0;              // 0 = shared frame vector; P = per-sample frame-input sequence
    float* scrBuRe = nullptr;      // scratch [kMaxChunk][P] (layers > 0)
    float* scrBuIm = nullptr;
    float* Xre = nullptr;          // scratch [kMaxChunk][P]: state trajectory over the block
    float* Xim = nullptr;
    float* S = nullptr;            // scratch [kMaxChunk][dOutPad]: skip projection
    float* H = nullptr;            // output rows [Trows][dOutPad]
    int T = 0;
};

// Frame-constant input projection for layer 0: bu = B*u + b (complex, split).
void frameInputScalar(const LayerWeights& w, const float* u, float* buRe, float* buIm);
void frameInputAVX2FMA3(const LayerWeights& w, const float* u, float* buRe, float* buIm);

// One layer, block form:   x_t = lam*x_{t-1} + B*u_t + b ;  h_t = (tanh(Re(C x_t) + c) + skip(u_t)) / sqrt(2)
void ssmLayerScalar(const LayerArgs& a);
// Fused complex update + scan + writeback + projection kernel (AVX2 + FMA3, float32).
void ssmComplexUpdateScanAVX2FMA3(const LayerArgs& a);

// Final multi-head linear layer (dot product with the selected head).
float headDotScalar(const float* h, const float* w, float b);
float headDotAVX2FMA3(const float* h, const float* w, float b);

// Number of times the AVX2/FMA3 layer kernel has been executed (used by tests to prove it is on the real path).
uint64_t avx2KernelCallCount();

}  // namespace pssm
