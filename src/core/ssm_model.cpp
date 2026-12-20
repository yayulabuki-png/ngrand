#include "ssm_model.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(_MSC_VER)
#include <malloc.h>
#endif

namespace pssm {

void* alignedAlloc(size_t bytes) {
    const size_t rounded = (bytes + 63) & ~size_t(63);
#if defined(_MSC_VER)
    void* p = _aligned_malloc(rounded ? rounded : 64, 64);
#else
    void* p = std::aligned_alloc(64, rounded ? rounded : 64);
#endif
    if (p) std::memset(p, 0, rounded ? rounded : 64);
    return p;
}

void alignedFree(void* p) {
#if defined(_MSC_VER)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

namespace {

const unsigned char kMagic[8] = {'P', 'S', 'S', 'M', 'W', '0', '0', '1'};
const int kLayerIn[kMaxLayers] = {88, 88, 60, 40};
const int kLayerOut[kMaxLayers] = {88, 60, 40, 20};
const bool kLayerSkip[kMaxLayers] = {false, true, true, true};

struct Cursor {
    const unsigned char* base;
    size_t size;
    size_t pos;
    bool ok = true;
    const float* take(size_t count) {
        pos = (pos + 63) & ~size_t(63);
        const size_t bytes = count * sizeof(float);
        if (pos + bytes > size) { ok = false; return nullptr; }
        const float* p = reinterpret_cast<const float*>(base + pos);
        pos += bytes;
        return p;
    }
};

}  // namespace

bool Model::load(const std::string& path, Model& out, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path; return false; }
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz < 128) { std::fclose(f); err = "file too small: " + path; return false; }
    AlignedArray<unsigned char> blob = makeAligned<unsigned char>(static_cast<size_t>(sz));
    const size_t got = std::fread(blob.get(), 1, static_cast<size_t>(sz), f);
    std::fclose(f);
    if (got != static_cast<size_t>(sz)) { err = "short read: " + path; return false; }

    const unsigned char* b = blob.get();
    if (std::memcmp(b, kMagic, 8) != 0) { err = "bad magic (not a .ssmw file or a Git LFS pointer): " + path; return false; }
    uint32_t h[7];
    std::memcpy(h, b + 8, sizeof(h));
    float meanStd[2];
    std::memcpy(meanStd, b + 36, sizeof(meanStd));
    uint32_t years[kMaxHeads];
    std::memcpy(years, b + 44, sizeof(years));

    Model m;
    m.sampleRate = static_cast<int>(h[0]);
    m.midiRate = static_cast<int>(h[1]);
    m.frameSamples = static_cast<int>(h[2]);
    m.nLayers = static_cast<int>(h[3]);
    m.nHeads = static_cast<int>(h[4]);
    m.stateSize = static_cast<int>(h[5]);
    m.audioMean = meanStd[0];
    m.audioStd = meanStd[1];
    std::memcpy(m.years, years, sizeof(years));
    if (m.nLayers != kMaxLayers || m.nHeads < 1 || m.nHeads > kMaxHeads || m.stateSize <= 0 ||
        m.stateSize % 32 != 0 || m.frameSamples < 1 ||
        m.midiRate * m.frameSamples != m.sampleRate) {
        // stateSize must be a multiple of 32 so the AVX2 kernel's 32-wide state groups cover the full vector without remainder
        err = "inconsistent header in " + path;
        return false;
    }

    Cursor c{b, static_cast<size_t>(sz), 84};
    const int P = m.stateSize;
    for (int l = 0; l < m.nLayers; ++l) {
        LayerWeights& w = m.layers[l];
        w.dIn = kLayerIn[l]; w.dOut = kLayerOut[l];
        w.dInPad = pad8(w.dIn); w.dOutPad = pad8(w.dOut);
        w.P = P; w.hasSkip = kLayerSkip[l];
        w.lamRe = c.take(P); w.lamIm = c.take(P);
        w.bBiasRe = c.take(P); w.bBiasIm = c.take(P);
        w.Bre = c.take(size_t(P) * w.dInPad); w.Bim = c.take(size_t(P) * w.dInPad);
        w.Cre = c.take(size_t(w.dOutPad) * P); w.CimNeg = c.take(size_t(w.dOutPad) * P);
        w.cBiasRe = c.take(w.dOutPad);
        w.skip = w.hasSkip ? c.take(size_t(w.dOutPad) * w.dInPad) : nullptr;
        if (!c.ok) { err = "truncated file: " + path; return false; }
        // every pad region of the next layer's input must match this layer's padded output
        if (l > 0 && w.dInPad != m.layers[l - 1].dOutPad) { err = "layer dimension mismatch"; return false; }
    }
    m.headPad = pad8(20);
    m.headW = c.take(size_t(m.nHeads) * m.headPad);
    m.headB = c.take(m.nHeads);
    if (!c.ok) { err = "truncated file (heads): " + path; return false; }

    // reject NaN/Inf anywhere in the weight payload
    const float* all = reinterpret_cast<const float*>(b);
    for (size_t i = 84 / 4 + 1; i < static_cast<size_t>(sz) / 4; ++i) {
        if (!std::isfinite(all[i])) { err = "non-finite weight in " + path; return false; }
    }

    m.fileBytes = static_cast<size_t>(sz);
    size_t slash = path.find_last_of("/\\");
    std::string base = slash == std::string::npos ? path : path.substr(slash + 1);
    if (base.size() > 5 && base.substr(base.size() - 5) == ".ssmw") base.resize(base.size() - 5);
    m.name = base;
    m.blob_ = std::move(blob);
    out = std::move(m);
    return true;
}

}  // namespace pssm
