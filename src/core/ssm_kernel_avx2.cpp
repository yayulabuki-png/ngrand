// AVX2 + FMA3 kernels for Piano-SSM. This translation unit (and only this one) is compiled with
// /arch:AVX2 (MSVC) or -mavx2 -mfma (GCC/Clang); the engine only calls it after a CPUID/XGETBV check.
// Keep the includes minimal: anything inline that is instantiated here must not leak AVX2 code into
// other translation units.
#include <immintrin.h>

#include <atomic>
#include <cstring>

#include "ssm_kernels.h"

namespace pssm {

namespace {

std::atomic<uint64_t> g_kernelCalls{0};

inline __m256 exp256(__m256 x) {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-88.3762626647949f)), _mm256_set1_ps(88.3762626647949f));
    __m256 fx = _mm256_floor_ps(_mm256_fmadd_ps(x, _mm256_set1_ps(1.44269504088896341f), _mm256_set1_ps(0.5f)));
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), x);
    const __m256 z = _mm256_mul_ps(x, x);
    __m256 y = _mm256_set1_ps(1.9875691500E-4f);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507E-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073E-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894E-2f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459E-1f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201E-1f));
    y = _mm256_fmadd_ps(y, z, x);
    y = _mm256_add_ps(y, _mm256_set1_ps(1.0f));
    __m256i n = _mm256_cvttps_epi32(fx);
    n = _mm256_slli_epi32(_mm256_add_epi32(n, _mm256_set1_epi32(0x7f)), 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(n));
}

// Cephes-style tanhf: polynomial for |x| < 0.625, exp based otherwise.
inline __m256 tanh256(__m256 x) {
    const __m256 signMask = _mm256_set1_ps(-0.0f);
    const __m256 sign = _mm256_and_ps(x, signMask);
    const __m256 ax = _mm256_min_ps(_mm256_andnot_ps(signMask, x), _mm256_set1_ps(12.0f));
    const __m256 e = exp256(_mm256_add_ps(ax, ax));
    __m256 big = _mm256_sub_ps(_mm256_set1_ps(1.0f), _mm256_div_ps(_mm256_set1_ps(2.0f), _mm256_add_ps(e, _mm256_set1_ps(1.0f))));
    big = _mm256_or_ps(big, sign);
    const __m256 z = _mm256_mul_ps(x, x);
    __m256 p = _mm256_set1_ps(-5.70498872745E-3f);
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(2.06390887954E-2f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(-5.37397155531E-2f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(1.33314422036E-1f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(-3.33332819422E-1f));
    const __m256 small = _mm256_fmadd_ps(_mm256_mul_ps(p, z), x, x);
    const __m256 useBig = _mm256_cmp_ps(ax, _mm256_set1_ps(0.625f), _CMP_GE_OQ);
    return _mm256_blendv_ps(small, big, useBig);
}

inline float hsum(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    return _mm_cvtss_f32(lo);
}

// x' = lam*x + bu   (complex, split re/im)  -> two FMA chains per vector
#define PSSM_STEP(xr, xi, lr, li, bur, bui)                          \
    {                                                                \
        const __m256 t1 = _mm256_fnmadd_ps((li), (xi), (bur));       \
        const __m256 t2 = _mm256_fmadd_ps((li), (xr), (bui));        \
        (xr) = _mm256_fmadd_ps((lr), (xr), t1);                      \
        (xi) = _mm256_fmadd_ps((lr), (xi), t2);                      \
    }

}  // namespace

uint64_t avx2KernelCallCount() { return g_kernelCalls.load(std::memory_order_relaxed); }

void frameInputAVX2FMA3(const LayerWeights& w, const float* u, float* buRe, float* buIm) {
    const int P = w.P, ip = w.dInPad;
    for (int tile = 0; tile < P / 8; ++tile) {
        __m256 ar = _mm256_load_ps(w.bBiasRe + tile * 8);
        __m256 ai = _mm256_load_ps(w.bBiasIm + tile * 8);
        const float* bre = w.Bre + size_t(tile) * ip * 8;
        const float* bim = w.Bim + size_t(tile) * ip * 8;
        for (int k = 0; k < ip; ++k) {
            const __m256 uk = _mm256_broadcast_ss(u + k);
            ar = _mm256_fmadd_ps(_mm256_load_ps(bre + k * 8), uk, ar);
            ai = _mm256_fmadd_ps(_mm256_load_ps(bim + k * 8), uk, ai);
        }
        _mm256_store_ps(buRe + tile * 8, ar);
        _mm256_store_ps(buIm + tile * 8, ai);
    }
}

void ssmComplexUpdateScanAVX2FMA3(const LayerArgs& a) {
    g_kernelCalls.fetch_add(1, std::memory_order_relaxed);
    const LayerWeights& w = *a.w;
    const int P = w.P, T = a.T, ip = w.dInPad, op = w.dOutPad;
    const int T4 = (T + 3) & ~3;

    // padded trajectory rows must be exactly zero for the output projection
    for (int t = T; t < T4; ++t) {
        std::memset(a.Xre + size_t(t) * P, 0, sizeof(float) * P);
        std::memset(a.Xim + size_t(t) * P, 0, sizeof(float) * P);
    }

    // ---- 1. input contribution B*u_t + b for every t (layers > 0); layer 0 reuses the frame constant ----
    const float* buR;
    const float* buI;
    size_t buStride;
    if (a.U) {
        for (int t0 = 0; t0 < T4; t0 += 4) {
            const float* u0 = a.U + size_t(t0) * ip;
            const float* u1 = u0 + ip;
            const float* u2 = u1 + ip;
            const float* u3 = u2 + ip;
            for (int tile = 0; tile < P / 8; ++tile) {
                const __m256 br0 = _mm256_load_ps(w.bBiasRe + tile * 8);
                const __m256 bi0 = _mm256_load_ps(w.bBiasIm + tile * 8);
                __m256 r0 = br0, r1 = br0, r2 = br0, r3 = br0;
                __m256 i0 = bi0, i1 = bi0, i2 = bi0, i3 = bi0;
                const float* bre = w.Bre + size_t(tile) * ip * 8;
                const float* bim = w.Bim + size_t(tile) * ip * 8;
                for (int k = 0; k < ip; ++k) {
                    const __m256 br = _mm256_load_ps(bre + k * 8);
                    const __m256 bi = _mm256_load_ps(bim + k * 8);
                    const __m256 c0 = _mm256_broadcast_ss(u0 + k);
                    const __m256 c1 = _mm256_broadcast_ss(u1 + k);
                    const __m256 c2 = _mm256_broadcast_ss(u2 + k);
                    const __m256 c3 = _mm256_broadcast_ss(u3 + k);
                    r0 = _mm256_fmadd_ps(br, c0, r0); i0 = _mm256_fmadd_ps(bi, c0, i0);
                    r1 = _mm256_fmadd_ps(br, c1, r1); i1 = _mm256_fmadd_ps(bi, c1, i1);
                    r2 = _mm256_fmadd_ps(br, c2, r2); i2 = _mm256_fmadd_ps(bi, c2, i2);
                    r3 = _mm256_fmadd_ps(br, c3, r3); i3 = _mm256_fmadd_ps(bi, c3, i3);
                }
                const size_t o = size_t(tile) * 8;
                _mm256_store_ps(a.scrBuRe + size_t(t0 + 0) * P + o, r0); _mm256_store_ps(a.scrBuIm + size_t(t0 + 0) * P + o, i0);
                _mm256_store_ps(a.scrBuRe + size_t(t0 + 1) * P + o, r1); _mm256_store_ps(a.scrBuIm + size_t(t0 + 1) * P + o, i1);
                _mm256_store_ps(a.scrBuRe + size_t(t0 + 2) * P + o, r2); _mm256_store_ps(a.scrBuIm + size_t(t0 + 2) * P + o, i2);
                _mm256_store_ps(a.scrBuRe + size_t(t0 + 3) * P + o, r3); _mm256_store_ps(a.scrBuIm + size_t(t0 + 3) * P + o, i3);
            }
        }
        buR = a.scrBuRe;
        buI = a.scrBuIm;
        buStride = static_cast<size_t>(P);
    } else {
        buR = a.buRe0;
        buI = a.buIm0;
        buStride = static_cast<size_t>(a.bu0Stride);
    }

    // ---- 2. state update + scan over the block, state kept in registers, trajectory written back ----
    for (int g = 0; g < P; g += 32) {
        __m256 xr0 = _mm256_load_ps(a.xre + g), xr1 = _mm256_load_ps(a.xre + g + 8);
        __m256 xr2 = _mm256_load_ps(a.xre + g + 16), xr3 = _mm256_load_ps(a.xre + g + 24);
        __m256 xi0 = _mm256_load_ps(a.xim + g), xi1 = _mm256_load_ps(a.xim + g + 8);
        __m256 xi2 = _mm256_load_ps(a.xim + g + 16), xi3 = _mm256_load_ps(a.xim + g + 24);
        for (int t = 0; t < T; ++t) {
            const float* br = buR + size_t(t) * buStride + g;
            const float* bi = buI + size_t(t) * buStride + g;
            PSSM_STEP(xr0, xi0, _mm256_load_ps(w.lamRe + g), _mm256_load_ps(w.lamIm + g), _mm256_load_ps(br), _mm256_load_ps(bi));
            PSSM_STEP(xr1, xi1, _mm256_load_ps(w.lamRe + g + 8), _mm256_load_ps(w.lamIm + g + 8), _mm256_load_ps(br + 8), _mm256_load_ps(bi + 8));
            PSSM_STEP(xr2, xi2, _mm256_load_ps(w.lamRe + g + 16), _mm256_load_ps(w.lamIm + g + 16), _mm256_load_ps(br + 16), _mm256_load_ps(bi + 16));
            PSSM_STEP(xr3, xi3, _mm256_load_ps(w.lamRe + g + 24), _mm256_load_ps(w.lamIm + g + 24), _mm256_load_ps(br + 24), _mm256_load_ps(bi + 24));
            float* xo = a.Xre + size_t(t) * P + g;
            float* yo = a.Xim + size_t(t) * P + g;
            _mm256_store_ps(xo, xr0); _mm256_store_ps(xo + 8, xr1); _mm256_store_ps(xo + 16, xr2); _mm256_store_ps(xo + 24, xr3);
            _mm256_store_ps(yo, xi0); _mm256_store_ps(yo + 8, xi1); _mm256_store_ps(yo + 16, xi2); _mm256_store_ps(yo + 24, xi3);
        }
        _mm256_store_ps(a.xre + g, xr0); _mm256_store_ps(a.xre + g + 8, xr1);
        _mm256_store_ps(a.xre + g + 16, xr2); _mm256_store_ps(a.xre + g + 24, xr3);
        _mm256_store_ps(a.xim + g, xi0); _mm256_store_ps(a.xim + g + 8, xi1);
        _mm256_store_ps(a.xim + g + 16, xi2); _mm256_store_ps(a.xim + g + 24, xi3);
    }

    // ---- 3. output projection  y = Re(C x) + c  (2 outputs x 2 time steps per pass) ----
    for (int o = 0; o < op; o += 2) {
        const float* cr0 = w.Cre + size_t(o) * P;
        const float* ci0 = w.CimNeg + size_t(o) * P;
        const float* cr1 = cr0 + P;
        const float* ci1 = ci0 + P;
        const float cb0 = w.cBiasRe[o], cb1 = w.cBiasRe[o + 1];
        for (int t0 = 0; t0 < T4; t0 += 2) {
            const float* xr0 = a.Xre + size_t(t0) * P;
            const float* xi0 = a.Xim + size_t(t0) * P;
            const float* xr1 = xr0 + P;
            const float* xi1 = xi0 + P;
            __m256 a00r = _mm256_setzero_ps(), a00i = a00r, a01r = a00r, a01i = a00r;
            __m256 a10r = a00r, a10i = a00r, a11r = a00r, a11i = a00r;
            for (int p = 0; p < P; p += 8) {
                const __m256 c0r = _mm256_load_ps(cr0 + p), c0i = _mm256_load_ps(ci0 + p);
                const __m256 c1r = _mm256_load_ps(cr1 + p), c1i = _mm256_load_ps(ci1 + p);
                const __m256 x0r = _mm256_load_ps(xr0 + p), x0i = _mm256_load_ps(xi0 + p);
                const __m256 x1r = _mm256_load_ps(xr1 + p), x1i = _mm256_load_ps(xi1 + p);
                a00r = _mm256_fmadd_ps(c0r, x0r, a00r); a00i = _mm256_fmadd_ps(c0i, x0i, a00i);
                a01r = _mm256_fmadd_ps(c0r, x1r, a01r); a01i = _mm256_fmadd_ps(c0i, x1i, a01i);
                a10r = _mm256_fmadd_ps(c1r, x0r, a10r); a10i = _mm256_fmadd_ps(c1i, x0i, a10i);
                a11r = _mm256_fmadd_ps(c1r, x1r, a11r); a11i = _mm256_fmadd_ps(c1i, x1i, a11i);
            }
            a.H[size_t(t0) * op + o] = hsum(_mm256_add_ps(a00r, a00i)) + cb0;
            a.H[size_t(t0 + 1) * op + o] = hsum(_mm256_add_ps(a01r, a01i)) + cb0;
            a.H[size_t(t0) * op + o + 1] = hsum(_mm256_add_ps(a10r, a10i)) + cb1;
            a.H[size_t(t0 + 1) * op + o + 1] = hsum(_mm256_add_ps(a11r, a11i)) + cb1;
        }
    }

    // ---- 4. skip projection (layers > 0) ----
    if (w.hasSkip) {
        for (int o = 0; o < op; o += 2) {
            const float* s0 = w.skip + size_t(o) * ip;
            const float* s1 = s0 + ip;
            for (int t0 = 0; t0 < T4; t0 += 2) {
                const float* u0 = a.U + size_t(t0) * ip;
                const float* u1 = u0 + ip;
                __m256 a00 = _mm256_setzero_ps(), a01 = a00, a10 = a00, a11 = a00;
                for (int k = 0; k < ip; k += 8) {
                    const __m256 w0 = _mm256_load_ps(s0 + k), w1 = _mm256_load_ps(s1 + k);
                    const __m256 v0 = _mm256_load_ps(u0 + k), v1 = _mm256_load_ps(u1 + k);
                    a00 = _mm256_fmadd_ps(w0, v0, a00); a01 = _mm256_fmadd_ps(w0, v1, a01);
                    a10 = _mm256_fmadd_ps(w1, v0, a10); a11 = _mm256_fmadd_ps(w1, v1, a11);
                }
                a.S[size_t(t0) * op + o] = hsum(a00);
                a.S[size_t(t0 + 1) * op + o] = hsum(a01);
                a.S[size_t(t0) * op + o + 1] = hsum(a10);
                a.S[size_t(t0 + 1) * op + o + 1] = hsum(a11);
            }
        }
    }

    // ---- 5. activation, residual and 1/sqrt(2); rows beyond T are cleared for the next layer ----
    const __m256 invSqrt2 = _mm256_set1_ps(0.70710678118654752440f);
    for (int t = 0; t < T; ++t) {
        float* h = a.H + size_t(t) * op;
        const float* s = a.S + size_t(t) * op;
        for (int o = 0; o < op; o += 8) {
            __m256 v = tanh256(_mm256_load_ps(h + o));
            if (w.hasSkip) v = _mm256_add_ps(v, _mm256_load_ps(s + o));
            _mm256_store_ps(h + o, _mm256_mul_ps(v, invSqrt2));
        }
    }
    for (int t = T; t < T4; ++t) std::memset(a.H + size_t(t) * op, 0, sizeof(float) * op);
}

float headDotAVX2FMA3(const float* h, const float* w, float b) {
    __m256 acc = _mm256_mul_ps(_mm256_load_ps(h), _mm256_load_ps(w));
    acc = _mm256_fmadd_ps(_mm256_load_ps(h + 8), _mm256_load_ps(w + 8), acc);
    acc = _mm256_fmadd_ps(_mm256_load_ps(h + 16), _mm256_load_ps(w + 16), acc);
    return hsum(acc) + b;
}

}  // namespace pssm
