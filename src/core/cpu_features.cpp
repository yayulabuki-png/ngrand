#include "cpu_features.h"

#include <cstdint>
#include <cstring>

#if defined(_MSC_VER)
#include <immintrin.h>
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif

namespace pssm {

namespace {

void cpuid(int leaf, int sub, unsigned out[4]) {
#if defined(_MSC_VER)
    int r[4];
    __cpuidex(r, leaf, sub);
    for (int i = 0; i < 4; ++i) out[i] = static_cast<unsigned>(r[i]);
#elif defined(__x86_64__) || defined(__i386__)
    __cpuid_count(leaf, sub, out[0], out[1], out[2], out[3]);
#else
    (void)leaf; (void)sub;
    out[0] = out[1] = out[2] = out[3] = 0;
#endif
}

uint64_t xgetbv0() {
#if defined(_MSC_VER)
    return _xgetbv(0);
#elif defined(__x86_64__) || defined(__i386__)
    uint32_t eax, edx;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return (static_cast<uint64_t>(edx) << 32) | eax;
#else
    return 0;
#endif
}

CpuFeatures detect() {
    CpuFeatures f;
    unsigned r[4] = {0, 0, 0, 0};
    cpuid(0, 0, r);
    const unsigned maxLeaf = r[0];
    char vendor[13];
    std::memcpy(vendor + 0, &r[1], 4);
    std::memcpy(vendor + 4, &r[3], 4);
    std::memcpy(vendor + 8, &r[2], 4);
    vendor[12] = 0;
    f.vendor = vendor;

    cpuid(0x80000000u, 0, r);
    if (r[0] >= 0x80000004u) {
        char brand[49] = {0};
        for (unsigned i = 0; i < 3; ++i) {
            cpuid(0x80000002u + i, 0, r);
            std::memcpy(brand + 16 * i, r, 16);
        }
        f.brand = brand;
    }

    if (maxLeaf < 1) return f;
    cpuid(1, 0, r);
    const unsigned ecx1 = r[2];
    f.fma3 = (ecx1 >> 12) & 1u;
    f.osxsave = (ecx1 >> 27) & 1u;
    f.avx = (ecx1 >> 28) & 1u;
    if (f.osxsave) {
        const uint64_t xcr0 = xgetbv0();
        f.osAvxState = (xcr0 & 0x6u) == 0x6u;  // XMM + YMM state enabled by the OS
    }
    if (maxLeaf >= 7) {
        cpuid(7, 0, r);
        f.avx2 = (r[1] >> 5) & 1u;
    }
    return f;
}

}  // namespace

const CpuFeatures& cpuFeatures() {
    static const CpuFeatures f = detect();
    return f;
}

}  // namespace pssm
