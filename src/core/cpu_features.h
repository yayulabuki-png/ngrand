#pragma once
#include <string>

namespace pssm {

struct CpuFeatures {
    bool avx = false;
    bool avx2 = false;
    bool fma3 = false;
    bool osxsave = false;
    bool osAvxState = false;  // XGETBV: OS saves YMM state
    bool usable() const { return avx && avx2 && fma3 && osxsave && osAvxState; }
    std::string vendor;
    std::string brand;
};

// Runs CPUID / XGETBV once and caches the result.
const CpuFeatures& cpuFeatures();

}  // namespace pssm
