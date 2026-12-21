#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace pssm {

constexpr int kKeys = 88;          // MIDI 21..108
constexpr int kMaxLayers = 4;
constexpr int kMaxHeads = 10;
constexpr int kMaxChunk = 64;      // maximum number of samples handled per kernel call

inline int pad8(int n) { return (n + 7) & ~7; }

void* alignedAlloc(size_t bytes);  // 64-byte aligned, zero-filled
void alignedFree(void* p);
struct AlignedDeleter { void operator()(void* p) const { alignedFree(p); } };
template <class T>
using AlignedArray = std::unique_ptr<T[], AlignedDeleter>;
template <class T>
AlignedArray<T> makeAligned(size_t count) {
    return AlignedArray<T>(static_cast<T*>(alignedAlloc(count * sizeof(T))));
}

struct LayerWeights {
    int dIn = 0, dOut = 0, dInPad = 0, dOutPad = 0, P = 0;
    bool hasSkip = false;
    const float* lamRe = nullptr;    // discretised eigenvalues  [P]
    const float* lamIm = nullptr;
    const float* bBiasRe = nullptr;  // discretised input bias   [P]
    const float* bBiasIm = nullptr;
    const float* Bre = nullptr;      // [P/8][dInPad][8]
    const float* Bim = nullptr;
    const float* Cre = nullptr;      // [dOutPad][P]
    const float* CimNeg = nullptr;   // [dOutPad][P], holds -Im(C)
    const float* cBiasRe = nullptr;  // [dOutPad]
    const float* skip = nullptr;     // [dOutPad][dInPad] or null
};

// A converted Piano-SSM checkpoint (.ssmw). Read-only after load; safe to share between threads.
class Model {
public:
    Model() = default;
    Model(Model&&) = default;
    Model& operator=(Model&&) = default;

    static bool load(const std::string& path, Model& out, std::string& err);
    // Copies one .ssmw payload into aligned owned memory; intended for non-realtime model selection.
    static bool loadFromMemory(const void* data, size_t bytes, const std::string& modelName,
                               Model& out, std::string& err);

    std::string name;
    int sampleRate = 0;
    int midiRate = 0;
    int frameSamples = 0;  // audio samples per MIDI control frame (sampleRate / midiRate)
    int nLayers = 0;
    int nHeads = 0;
    int stateSize = 0;
    float audioMean = 0.f, audioStd = 1.f;
    uint32_t years[kMaxHeads] = {};
    LayerWeights layers[kMaxLayers];
    const float* headW = nullptr;  // [nHeads][headPad]
    const float* headB = nullptr;  // [nHeads]
    int headPad = 0;
    size_t fileBytes = 0;

private:
    static bool loadOwnedBuffer(AlignedArray<unsigned char> blob, size_t bytes,
                                const std::string& modelName, Model& out, std::string& err);
    AlignedArray<unsigned char> blob_;
};

}  // namespace pssm
