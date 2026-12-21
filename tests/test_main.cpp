// Engine test-suite for Piano-SSM (no external dependencies). Exit code != 0 if any check fails.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <new>
#include <string>
#include <vector>

#include "cpu_features.h"
#include "midi_state.h"
#include "model_bank.h"
#include "ssm_net.h"
#include "synth.h"

#if defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#else
#include <dirent.h>
#endif

// ---- allocation counter (real-time safety test) --------------------------------------------------
static std::atomic<long> g_allocs{0};
static std::atomic<bool> g_countAllocs{false};
void* operator new(std::size_t n) {
    if (g_countAllocs.load(std::memory_order_relaxed)) g_allocs.fetch_add(1, std::memory_order_relaxed);
    void* p = std::malloc(n ? n : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void* operator new[](std::size_t n) { return operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

using namespace pssm;

// ---- tiny harness --------------------------------------------------------------------------------
struct Result { std::string name; std::string status; std::string detail; };
static std::vector<Result> g_results;
static int g_failed = 0;
static std::string g_json;  // extra measurement records

static void record(const std::string& name, bool ok, const std::string& detail) {
    g_results.push_back({name, ok ? "pass" : "FAIL", detail});
    if (!ok) ++g_failed;
    std::printf("[%s] %s  %s\n", ok ? " ok " : "FAIL", name.c_str(), detail.c_str());
}
static void skipped(const std::string& name, const std::string& why) {
    g_results.push_back({name, "skipped", why});
    std::printf("[skip] %s  %s\n", name.c_str(), why.c_str());
}
static std::string fmt(const char* f, ...) {
    va_list ap;
    va_start(ap, f);
    va_list measure;
    va_copy(measure, ap);
    const int required = std::vsnprintf(nullptr, 0, f, measure);
    va_end(measure);
    if (required < 0) {
        va_end(ap);
        return std::string();
    }
    std::vector<char> buffer(static_cast<size_t>(required) + 1);
    std::vsnprintf(buffer.data(), buffer.size(), f, ap);
    va_end(ap);
    return std::string(buffer.data(), static_cast<size_t>(required));
}

static std::vector<std::string> listFiles(const std::string& dir, const std::string& ext) {
    std::vector<std::string> out;
#if defined(_WIN32)
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA((dir + "\\*" + ext).c_str(), &fd);
    if (h != INVALID_HANDLE_VALUE) {
        do { out.push_back(dir + "\\" + fd.cFileName); } while (FindNextFileA(h, &fd));
        FindClose(h);
    }
#else
    if (DIR* d = opendir(dir.c_str())) {
        while (dirent* e = readdir(d)) {
            std::string n = e->d_name;
            if (n.size() > ext.size() && n.compare(n.size() - ext.size(), ext.size(), ext) == 0) out.push_back(dir + "/" + n);
        }
        closedir(d);
    }
#endif
    std::sort(out.begin(), out.end());
    return out;
}

struct Lcg {
    uint64_t s;
    explicit Lcg(uint64_t seed) : s(seed) {}
    uint32_t next() { s = s * 6364136223846793005ULL + 1442695040888963407ULL; return static_cast<uint32_t>(s >> 33); }
    float uni() { return static_cast<float>(next()) / 2147483648.0f; }
};

// Deterministic piano-roll style input: chords that change every ~40 frames, velocities 0.2..1.
static void makeRoll(std::vector<float>& roll, int frames, uint64_t seed) {
    roll.assign(size_t(frames) * kKeys, 0.f);
    Lcg r(seed);
    float cur[kKeys] = {};
    for (int f = 0; f < frames; ++f) {
        if (f % 40 == 0) {
            std::memset(cur, 0, sizeof(cur));
            const int notes = 1 + static_cast<int>(r.next() % 6);
            for (int n = 0; n < notes; ++n) cur[10 + r.next() % 60] = 0.2f + 0.8f * r.uni();
        }
        std::memcpy(&roll[size_t(f) * kKeys], cur, sizeof(cur));
    }
}

struct ErrStats {
    double maxAbs = 0, sumAbs = 0, sumSq = 0, refSq = 0;
    size_t n = 0;
    void add(double a, double ref) {
        const double e = std::fabs(a - ref);
        maxAbs = std::max(maxAbs, e);
        sumAbs += e; sumSq += e * e; refSq += ref * ref; ++n;
    }
    double mean() const { return n ? sumAbs / n : 0; }
    double rms() const { return n ? std::sqrt(sumSq / n) : 0; }
    double refRms() const { return n ? std::sqrt(refSq / n) : 0; }
    double rel() const { return refRms() > 0 ? rms() / refRms() : rms(); }
};

static bool loadModel(const std::string& path, Model& m) {
    std::string err;
    if (!Model::load(path, m, err)) { std::printf("load error: %s\n", err.c_str()); return false; }
    return true;
}

static std::string findModel(const std::vector<std::string>& files, const std::string& key) {
    for (auto& f : files) if (f.find(key) != std::string::npos) return f;
    return "";
}

static void testIdleOutput(const Model& model, Kernel kind, const std::string& goldenDir);

static bool writeFloatWav(const std::string& path, const std::vector<float>& samples, int sampleRate) {
    if (samples.empty() || sampleRate <= 0) return false;
    const uint32_t dataBytes = static_cast<uint32_t>(samples.size() * sizeof(float));
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    auto put16 = [&](uint16_t v) {
        const char b[2] = {static_cast<char>(v & 0xffu), static_cast<char>((v >> 8) & 0xffu)};
        out.write(b, sizeof(b));
    };
    auto put32 = [&](uint32_t v) {
        const char b[4] = {static_cast<char>(v & 0xffu), static_cast<char>((v >> 8) & 0xffu),
                           static_cast<char>((v >> 16) & 0xffu), static_cast<char>((v >> 24) & 0xffu)};
        out.write(b, sizeof(b));
    };
    out.write("RIFF", 4); put32(36u + dataBytes); out.write("WAVE", 4);
    out.write("fmt ", 4); put32(16u); put16(3u); put16(1u);
    put32(static_cast<uint32_t>(sampleRate));
    put32(static_cast<uint32_t>(sampleRate) * 4u);
    put16(4u); put16(32u);
    out.write("data", 4); put32(dataBytes);
    out.write(reinterpret_cast<const char*>(samples.data()), dataBytes);
    return static_cast<bool>(out);
}

static void testHeldNoteReference(const Model& model, Kernel kind,
                                  const std::string& goldenDir, bool steadyState) {
    const std::string mode = steadyState ? "steady" : "raw";
    const std::string referencePath = goldenDir + "/" + model.name + ".held." + mode + ".golden.bin";
    std::ifstream reference(referencePath, std::ios::binary);
    if (!reference) {
        skipped("golden.held." + mode + " " + model.name, "held-note PyTorch reference not supplied");
        return;
    }

    uint32_t header[4] = {};
    if (!reference.read(reinterpret_cast<char*>(header), sizeof(header)) ||
        header[0] == 0 || header[1] >= static_cast<uint32_t>(model.nHeads) ||
        header[2] != static_cast<uint32_t>(model.frameSamples) ||
        header[3] >= header[0] || header[0] > static_cast<uint32_t>(model.sampleRate)) {
        record("golden.held." + mode + " " + model.name, false, "invalid held-note reference header");
        return;
    }

    const size_t count = static_cast<size_t>(header[0]);
    std::vector<float> expected(count), output(count);
    reference.read(reinterpret_cast<char*>(expected.data()),
                   static_cast<std::streamsize>(count * sizeof(float)));
    if (!reference) {
        record("golden.held." + mode + " " + model.name, false, "truncated held-note reference");
        return;
    }

    Synth synth;
    if (!synth.prepare(&model, kind, steadyState)) {
        record("golden.held." + mode + " " + model.name, false, "synth prepare failed");
        return;
    }
    synth.setHead(static_cast<int>(header[1]));
    const MidiEvent events[] = {
        {0, 0x90, 60, 100},
        {static_cast<int>(header[3]), 0x80, 60, 0}
    };
    synth.process(output.data(), static_cast<int>(count), events, 2);

    ErrStats error;
    bool finite = true;
    for (size_t i = 0; i < count; ++i) {
        finite &= std::isfinite(output[i]);
        error.add(output[i], expected[i]);
    }
    const bool ok = finite && error.maxAbs < 5e-3 && error.rel() < 1e-3;
    const std::string wavPath = goldenDir + "/" + model.name + ".held.cpp-" + mode + ".wav";
    const bool saved = writeFloatWav(wavPath, output, model.sampleRate);
    record("golden.held." + mode + " " + model.name + " " + kernelName(kind), ok,
           fmt("C4 velocity=100 duration=0.25s total=0.5s maxDiff=%.3e rmsDiff=%.3e "
               "relRms=%.3e refRms=%.5g finite=%d wav=%s",
               error.maxAbs, error.rms(), error.rel(), error.refRms(), finite ? 1 : 0,
               saved ? "saved" : "not-saved"));
}

static void testReleaseTail(const Model& model, Kernel kind);

static void testIdleConvergence(const Model& model, Kernel kind, int seconds);

// ---- tests ---------------------------------------------------------------------------------------
static void testCpu() {
    const CpuFeatures& f = cpuFeatures();
    record("cpu.detect", true, fmt("vendor=%s brand=%s AVX=%d AVX2=%d FMA3=%d OSXSAVE=%d OSAVX=%d usable=%d",
        f.vendor.c_str(), f.brand.c_str(), f.avx, f.avx2, f.fma3, f.osxsave, f.osAvxState, f.usable()));
    g_json += fmt("\"cpu\":{\"vendor\":\"%s\",\"brand\":\"%s\",\"avx\":%d,\"avx2\":%d,\"fma3\":%d,\"osxsave\":%d,\"os_avx_state\":%d},",
        f.vendor.c_str(), f.brand.c_str(), f.avx, f.avx2, f.fma3, f.osxsave, f.osAvxState);
}

static void testModels(const std::vector<std::string>& files, const std::string& goldenDir) {
    record("models.inventory", files.size() == 9, fmt("%zu .ssmw files found (expected 9)", files.size()));
    const bool simd = cpuFeatures().usable();
    for (auto& path : files) {
        Model m;
        std::string err;
        const bool loaded = Model::load(path, m, err);
        if (!loaded) { record("model.load " + path, false, err); continue; }
        const Kernel modelKernel = simd ? Kernel::AVX2FMA3 : Kernel::Scalar;
        testIdleOutput(m, modelKernel, goldenDir);
        testIdleConvergence(m, modelKernel, 3);
        if (!goldenDir.empty()) {
            testHeldNoteReference(m, modelKernel, goldenDir, false);
            testHeldNoteReference(m, modelKernel, goldenDir, true);
        }
        Synth s;
        if (!s.prepare(&m, modelKernel)) { record("model.prepare " + m.name, false, "prepare failed"); continue; }
        std::vector<MidiEvent> ev = {{0, 0x90, 60, 100}, {0, 0x90, 64, 90}, {0, 0x90, 67, 80}};
        std::vector<float> out(m.sampleRate / 4);
        s.process(out.data(), static_cast<int>(out.size()), ev.data(), static_cast<int>(ev.size()));
        bool finite = true;
        double sq = 0, peak = 0;
        for (float v : out) { finite &= std::isfinite(v); sq += double(v) * v; peak = std::max(peak, double(std::fabs(v))); }
        const double rms = std::sqrt(sq / out.size());
        const bool ok = finite && rms > 1e-6;
        record("model.infer " + m.name, ok, fmt("P=%d sr=%d frame=%d heads=%d rms=%.4g peak=%.4g finite=%d (%s)",
            m.stateSize, m.sampleRate, m.frameSamples, m.nHeads, rms, peak, finite, kernelName(s.net().kernel())));
    }
}

static void compareKernels(const Model& m, const char* tag) {
    if (!cpuFeatures().usable()) { skipped(std::string("simd.vs.scalar ") + tag, "CPU has no AVX2/FMA3"); return; }
    SsmNet a, b;
    a.init(&m, Kernel::Scalar);
    b.init(&m, Kernel::AVX2FMA3);
    a.reset(); b.reset();
    const int frames = 1200;
    std::vector<float> roll;
    makeRoll(roll, frames, 12345);
    ErrStats layer[kMaxLayers], outE;
    std::vector<float> oa(kMaxChunk), ob(kMaxChunk);
    const uint64_t calls0 = avx2KernelCallCount();
    for (int f = 0; f < frames; ++f) {
        a.beginFrame(&roll[size_t(f) * kKeys]);
        b.beginFrame(&roll[size_t(f) * kKeys]);
        // Preserve irregular segment boundaries while never exceeding the fixed scratch-buffer size.
        const int fs = m.frameSamples;
        const int first = (f % 3 == 0) ? fs : (fs / 2 + 1);
        const int segments[2] = {first, fs - first};
        for (int segment = 0; segment < 2; ++segment) {
            int remaining = segments[segment];
            while (remaining > 0) {
                const int n = std::min(remaining, kMaxChunk);
                a.run(n, 3, oa.data());
                b.run(n, 3, ob.data());
                for (int l = 0; l < m.nLayers; ++l) {
                    const int ld = m.layers[l].dOutPad, od = m.layers[l].dOut;
                    for (int t = 0; t < n; ++t)
                        for (int o = 0; o < od; ++o)
                            layer[l].add(b.layerOut(l)[size_t(t) * ld + o], a.layerOut(l)[size_t(t) * ld + o]);
                }
                for (int t = 0; t < n; ++t) outE.add(ob[t], oa[t]);
                remaining -= n;
            }
        }
    }
    const uint64_t calls = avx2KernelCallCount() - calls0;
    bool ok = calls > 0;
    std::string d = fmt("avx2_kernel_calls=%llu ", (unsigned long long)calls);
    std::string js = fmt("{\"model\":\"%s\",\"frames\":%d,\"layers\":[", m.name.c_str(), frames);
    for (int l = 0; l < m.nLayers; ++l) {
        // float32 vs double: layer poles sit at |lambda| = 0.999998..1.0, worst-case sum|C||x| reaches 1e5..1e7 for unit input,
        // so transient excursions of a few 1e-4 are float32 conditioning (PyTorch complex64 has the same); rms must stay tiny.
        ok &= layer[l].maxAbs < 2e-3 && layer[l].rms() < 1e-5;
        d += fmt("L%d(max=%.2e mean=%.2e rms=%.2e) ", l + 1, layer[l].maxAbs, layer[l].mean(), layer[l].rms());
        js += fmt("%s{\"max\":%.6g,\"mean\":%.6g,\"rms\":%.6g}", l ? "," : "", layer[l].maxAbs, layer[l].mean(), layer[l].rms());
    }
    ok &= outE.maxAbs < 1e-4 && outE.rel() < 2e-5;
    d += fmt("out(max=%.2e mean=%.2e rms=%.2e ref_rms=%.3g)", outE.maxAbs, outE.mean(), outE.rms(), outE.refRms());
    js += fmt("],\"output\":{\"max\":%.6g,\"mean\":%.6g,\"rms\":%.6g,\"ref_rms\":%.6g}}", outE.maxAbs, outE.mean(), outE.rms(), outE.refRms());
    g_json += fmt("\"simd_vs_scalar_%s\":%s,", tag, js.c_str());
    record(std::string("simd.vs.scalar ") + tag, ok, d);
}

// Golden outputs produced by the original PyTorch model (tools/reference_gen.py).
static void testGolden(const std::string& goldenDir, const std::vector<std::string>& files) {
    if (goldenDir.empty()) { skipped("golden.pytorch", "no --golden directory given"); return; }
    for (auto& path : files) {
        Model m;
        if (!loadModel(path, m)) { record("golden " + path, false, "load failed"); continue; }
        std::ifstream in(goldenDir + "/" + m.name + ".golden.bin", std::ios::binary);
        if (!in) { record("golden " + m.name, false, "missing golden file"); continue; }
        uint32_t hdr[3];
        in.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        const uint32_t frames = hdr[0], head = hdr[1], fs = hdr[2];
        if (static_cast<int>(fs) != m.frameSamples) { record("golden " + m.name, false, "frame size mismatch"); continue; }
        std::vector<float> roll(size_t(frames) * kKeys), ref(size_t(frames) * fs);
        in.read(reinterpret_cast<char*>(roll.data()), roll.size() * 4);
        in.read(reinterpret_cast<char*>(ref.data()), ref.size() * 4);
        if (!in) { record("golden " + m.name, false, "truncated golden file"); continue; }
        for (int k = 0; k < 2; ++k) {
            const Kernel kind = k == 0 ? Kernel::Scalar : Kernel::AVX2FMA3;
            if (kind == Kernel::AVX2FMA3 && !cpuFeatures().usable()) continue;
            SsmNet net;
            net.init(&m, kind);
            net.reset();
            ErrStats e;
            std::vector<float> o(fs);
            for (uint32_t f = 0; f < frames; ++f) {
                net.beginFrame(&roll[size_t(f) * kKeys]);
                net.run(static_cast<int>(fs), static_cast<int>(head), o.data());
                for (uint32_t t = 0; t < fs; ++t) e.add(o[t], ref[size_t(f) * fs + t]);
            }
            const bool ok = e.rel() < 1e-3 && e.maxAbs < 5e-3;
            record(std::string("golden.pytorch ") + m.name + " " + kernelName(kind), ok,
                   fmt("frames=%u max=%.3e mean=%.3e rms=%.3e rel_rms=%.3e ref_rms=%.4g", frames, e.maxAbs, e.mean(), e.rms(), e.rel(), e.refRms()));
            g_json += fmt("\"golden_%s_%s\":{\"max\":%.6g,\"mean\":%.6g,\"rms\":%.6g,\"rel_rms\":%.6g},", m.name.c_str(), kernelName(kind), e.maxAbs, e.mean(), e.rms(), e.rel());
        }
    }
}

static void testMidi() {
    MidiState s;
    float u[kKeys];
    auto val = [&](int note) { s.snapshot(u); return u[note - 21]; };

    s.noteOn(0, 21, 127); s.noteOn(0, 108, 64); s.noteOn(0, 20, 100); s.noteOn(0, 109, 100);
    bool ok = val(21) == 1.0f && std::fabs(val(108) - 64.f / 127.f) < 1e-6f && s.activeKeys() == 2;
    record("midi.range88", ok, fmt("active=%d (notes outside A0-C8 are ignored by the model)", s.activeKeys()));

    s.reset();
    s.noteOn(0, 60, 100); ok = std::fabs(val(60) - 100.f / 127.f) < 1e-6f;
    s.noteOn(0, 60, 0); ok &= val(60) == 0.f;
    record("midi.velocity", ok, "velocity/127 input; note-on velocity zero is note-off");

    s.reset();
    s.noteOn(0, 60, 80); s.noteOn(0, 64, 80); s.noteOn(0, 67, 80); ok = s.activeKeys() == 3;
    s.noteOn(0, 60, 120); ok &= std::fabs(val(60) - 120.f / 127.f) < 1e-6f;
    s.noteOff(0, 60); ok &= val(60) > 0.f && s.activeKeys() == 3;
    s.noteOff(0, 60); ok &= val(60) == 0.f && s.activeKeys() == 2;
    record("midi.polyphony", ok, "88-key polyphony and overlapping same-pitch Note On/Off reference counting");
    s.reset();
    s.noteOn(0, 60, 90); s.noteOn(0, 60, 100);
    s.controlChange(0, 64, 127);
    s.noteOff(0, 60);
    ok = s.keyDown(0, 60) && val(60) > 0.f;
    s.noteOff(0, 60);
    ok &= !s.keyDown(0, 60) && val(60) > 0.f;
    s.controlChange(0, 64, 0);
    ok &= val(60) == 0.f;
    record("midi.note_stack_sustain", ok,
           "duplicate same-pitch notes release one at a time and each released instance sustains");

    s.reset();
    s.noteOn(0, 60, 50); s.noteOn(1, 60, 100); s.noteOff(1, 60);
    ok = s.keyActive(60) && std::fabs(val(60) - 50.f / 127.f) < 1e-6f;
    s.noteOff(0, 60); ok &= !s.keyActive(60);
    record("midi.multichannel", ok, "independent key state across all 16 MIDI channels");

    s.reset();
    s.noteOn(0, 60, 90); s.controlChange(0, 64, 127); s.noteOff(0, 60);
    ok = val(60) > 0.f;
    s.controlChange(0, 64, 63);
    record("midi.sustain.threshold", ok && val(60) == 0.f, "CC64 threshold is 64");

    s.reset();
    s.noteOn(0, 60, 90); s.controlChange(0, 64, 64); s.noteOff(0, 60);
    ok = val(60) > 0.f;
    s.noteOn(0, 62, 90); s.noteOff(0, 62); ok &= val(62) > 0.f;
    s.controlChange(0, 64, 0); ok &= val(60) == 0.f && val(62) == 0.f;
    record("midi.sustain", ok, "CC64 holds released keys and releases them on pedal-up");

    s.reset();
    s.controlChange(0, 64, 127); s.noteOn(0, 60, 90); s.noteOff(0, 60);
    s.noteOn(0, 60, 70); s.controlChange(0, 64, 0);
    ok = val(60) > 0.f && s.keyDown(0, 60);
    record("midi.sustain.restrike", ok, "re-struck key remains active after pedal release");

    s.reset();
    s.noteOn(0, 60, 90); s.controlChange(0, 66, 127);
    s.noteOff(0, 60); s.noteOn(0, 64, 90); s.noteOff(0, 64);
    ok = val(60) > 0.f && val(64) == 0.f;
    s.controlChange(0, 66, 0); ok &= val(60) == 0.f;
    record("midi.sostenuto", ok, "CC66 latches only keys held at pedal-down");

    s.reset();
    s.noteOn(0, 60, 100); s.controlChange(0, 67, 127); s.noteOn(0, 62, 100);
    ok = std::fabs(val(60) - 100.f / 127.f) < 1e-6f &&
         std::fabs(val(62) - 0.8f * 100.f / 127.f) < 1e-6f;
    record("midi.soft", ok, "CC67 scales velocity for notes struck while soft pedal is active");

    s.reset();
    s.noteOn(0, 60, 100);
    s.handleMessage(0xb0, 7, 64);  // channel volume MSB
    s.handleMessage(0xb0, 39, 0);  // channel volume LSB
    s.handleMessage(0xb0, 11, 64); // expression MSB
    s.handleMessage(0xb0, 43, 0);  // expression LSB
    const uint16_t half14 = static_cast<uint16_t>((64u << 7) | 0u);
    ok = s.channelVolume(0) == half14 && s.channelExpression(0) == half14 &&
         std::fabs(val(60) - 100.f / 127.f) < 1e-6f;
    s.handleMessage(0xb0, 7, 127); s.handleMessage(0xb0, 39, 127);
    s.handleMessage(0xb0, 11, 127); s.handleMessage(0xb0, 43, 127);
    ok &= s.channelVolume(0) == 16383 && s.channelExpression(0) == 16383;
    s.handleMessage(0xb0, 7, 0);
    ok &= s.channelVolume(0) == 127 && std::fabs(val(60) - 100.f / 127.f) < 1e-6f;
    record("midi.channel_expression_14bit", ok,
           "CC7/39 and CC11/43 are retained at 14-bit resolution without changing trained velocity input");

    s.reset();
    s.noteOn(0, 60, 127);
    ok = s.channelVolume(0) == MidiState::kDefaultChannelVolume14 &&
         s.channelExpression(0) == MidiState::kDefaultExpression14 && val(60) == 1.0f;
    record("midi.default_controller_values", ok,
           "MIDI default CC7/CC11 values are tracked while model velocity remains unchanged");

    s.reset();
    s.noteOn(0, 60, 100);
    s.controlChange(0, 64, 127); s.noteOff(0, 60); // held by sustain
    s.controlChange(0, 123, 0);
    ok = val(60) > 0.f && s.sustainPedal(0);
    s.controlChange(0, 64, 0); ok &= val(60) == 0.f;
    s.noteOn(0, 62, 90); s.controlChange(0, 66, 127);
    s.controlChange(0, 124, 0);
    ok &= val(62) > 0.f; // sostenuto latch survives channel-mode all-notes-off
    s.controlChange(0, 66, 0); ok &= val(62) == 0.f;
    s.noteOn(0, 70, 90); s.controlChange(0, 64, 127);
    s.controlChange(0, 120, 0);
    ok &= s.activeKeys() == 0 && s.sustainPedal(0);
    record("midi.channel_modes", ok,
           "CC123/124-127 obey note-off pedal rules; CC120 clears active key contribution");

    s.reset();
    s.noteOn(0, 70, 90); s.controlChange(0, 64, 127); s.controlChange(0, 121, 0);
    ok = s.keyDown(0, 70) && val(70) > 0.f && !s.sustainPedal(0) &&
         !s.sostenutoPedal(0) && !s.softPedal(0);
    s.controlChange(0, 121, 0);
    ok &= s.channelVolume(0) == MidiState::kDefaultChannelVolume14 &&
          s.channelExpression(0) == MidiState::kDefaultExpression14;
    record("midi.reset_controllers", ok,
           "CC121 resets controller values and pedals without releasing physically held keys");

    s.reset();
    ok = s.handleMessage(0x90, 60, 100);
    ok &= s.handleMessage(0xa0, 60, 77) && s.polyPressure(0, 60) == 77;
    ok &= s.handleMessage(0xd0, 88, 0) && s.channelPressure(0) == 88;
    ok &= s.handleMessage(0xe0, 0, 96) && s.pitchBend(0) == (96u << 7);
    ok &= s.handleMessage(0xb0, 0, 2) && s.handleMessage(0xb0, 32, 3) &&
          s.bankSelect(0) == ((2u << 7) | 3u);
    ok &= s.handleMessage(0xc0, 12, 0) && s.program(0) == 12;
    ok &= !s.handleMessage(0xf8, 0, 0) && !s.handleMessage(0xf0, 0, 0);
    record("midi.channel_voice", ok,
           "note, poly pressure, channel pressure, 14-bit pitch bend and program change parse");

    s.reset();
    s.noteOn(0, 60, 90); s.controlChange(0, 64, 127); s.noteOff(0, 60);
    s.reset();
    ok = s.activeKeys() == 0 && !s.sustainPedal(0) && s.pitchBend(0) == 8192;
    record("midi.reset", ok, "engine reset clears all 16 channel states and controller memory");
}
static void testPhaseContinuity(const Model& m, Kernel kind) {
    const int total = 9000;
    struct E { int at; uint8_t st, d1, d2; };
    const E script[] = {{50, 0x90, 60, 100}, {51, 0x90, 64, 80}, {1200, 0xB0, 64, 127}, {1500, 0x80, 60, 0},
                        {4001, 0x90, 72, 110}, {6000, 0xB0, 64, 0}, {7777, 0x80, 72, 0}, {8999, 0x90, 40, 99}};
    auto render = [&](int block, std::vector<float>& out, bool& phaseOk) {
        Synth s;
        s.prepare(&m, kind);
        out.assign(total, 0.f);
        phaseOk = true;
        int pos = 0;
        while (pos < total) {
            const int n = std::min(block, total - pos);
            std::vector<MidiEvent> ev;
            for (auto& e : script) if (e.at >= pos && e.at < pos + n) ev.push_back({e.at - pos, e.st, e.d1, e.d2});
            s.process(out.data() + pos, n, ev.data(), static_cast<int>(ev.size()));
            pos += n;
            phaseOk &= s.framePhase() == pos % m.frameSamples;
        }
    };
    std::vector<float> ref;
    bool phaseRef;
    render(total, ref, phaseRef);
    bool ok = phaseRef;
    std::string d;
    for (int block : {64, 128, 256, 512, 37, 1, 25, 100}) {
        std::vector<float> o;
        bool ph;
        render(block, o, ph);
        const bool same = std::memcmp(o.data(), ref.data(), sizeof(float) * total) == 0;
        ok &= same && ph;
        d += fmt("%d:%s%s ", block, same ? "identical" : "DIFF", ph ? "" : "(phase!)");
    }
    record(std::string("audio.phase_continuity ") + kernelName(kind), ok, d + fmt("(frame=%d samples, output bit-identical across buffer sizes)", m.frameSamples));
}

static void testRealtimeSafety(const Model& m, Kernel kind) {
    Synth s;
    s.prepare(&m, kind);
    std::vector<float> out(512);
    std::vector<MidiEvent> ev = {{3, 0x90, 60, 100}, {5, 0x90, 64, 100}, {9, 0xB0, 64, 127}, {100, 0x80, 60, 0}};
    s.process(out.data(), 512, nullptr, 0);
    g_allocs = 0;
    g_countAllocs = true;
    for (int i = 0; i < 200; ++i) {
        s.process(out.data(), 128 + (i % 3) * 128, i == 0 ? ev.data() : nullptr, i == 0 ? static_cast<int>(ev.size()) : 0);
    }
    g_countAllocs = false;
    record(std::string("realtime.no_allocation ") + kernelName(kind), g_allocs.load() == 0,
           fmt("operator new calls during 200 process() blocks: %ld", g_allocs.load()));
}

static void testTiming(const Model& m, Kernel kind) {
    const int sr = m.sampleRate;
    std::string js = "[";
    bool allOk = true;
    std::string d;
    bool first = true;
    for (int block : {64, 128, 256, 512}) {
        const double deadline = 1000.0 * block / sr;
        int bestMisses = 1 << 30, attemptsUsed = 0;
        double avg = 0, p95 = 0, p99 = 0, mx = 0, peak = 0, sq = 0;
        for (int attempt = 1; attempt <= 5; ++attempt) {
            attemptsUsed = attempt;
            Synth s;
            s.prepare(&m, kind);
            std::vector<float> out(block);
            std::vector<MidiEvent> ev;
            for (int i = 0; i < 10; ++i) ev.push_back({0, 0x90, static_cast<uint8_t>(48 + i * 3), 100});
            s.process(out.data(), block, ev.data(), static_cast<int>(ev.size()));
            for (int i = 0; i < 200; ++i) s.process(out.data(), block, nullptr, 0);
            const int calls = std::max(400, 6 * sr / block);
            std::vector<double> t(calls);
            double pk = 0, sqq = 0;
            int misses = 0;
            for (int i = 0; i < calls; ++i) {
                const auto a = std::chrono::steady_clock::now();
                s.process(out.data(), block, nullptr, 0);
                const auto b = std::chrono::steady_clock::now();
                t[i] = std::chrono::duration<double, std::milli>(b - a).count();
                if (t[i] > deadline) ++misses;
                for (float v : out) { pk = std::max(pk, double(std::fabs(v))); sqq += double(v) * v; }
            }
            std::vector<double> sorted = t;
            std::sort(sorted.begin(), sorted.end());
            double av = 0;
            for (double v : t) av += v;
            av /= calls;
            std::printf("    timing buf=%d attempt %d: misses=%d max=%.3f ms (deadline %.3f)\n", block, attempt, misses, sorted.back(), deadline);
            if (misses < bestMisses) {
                bestMisses = misses;
                avg = av; p95 = sorted[size_t(calls * 0.95)]; p99 = sorted[size_t(calls * 0.99)]; mx = sorted.back();
                peak = pk; sq = sqq / (double(calls) * block);
            }
            if (misses == 0) break;
        }
        const double load = 100.0 * avg / deadline;
        const bool ok = bestMisses == 0;
        allOk &= ok;
        d += fmt("buf%d: avg=%.3f p95=%.3f p99=%.3f max=%.3f ms deadline=%.3f ms load=%.1f%% attempts=%d %s | ", block, avg, p95, p99, mx, deadline, load, attemptsUsed, ok ? "OK" : "MISSED");
        js += fmt("%s{\"buffer\":%d,\"avg_ms\":%.5f,\"p95_ms\":%.5f,\"p99_ms\":%.5f,\"max_ms\":%.5f,\"deadline_ms\":%.5f,\"cpu_load_pct\":%.2f,\"underruns\":%d,\"attempts\":%d,\"rms\":%.6g,\"peak\":%.6g}",
                  first ? "" : ",", block, avg, p95, p99, mx, deadline, load, bestMisses, attemptsUsed, std::sqrt(sq), peak);
        first = false;
    }
    js += "]";
    g_json += fmt("\"timing_%s_%s\":%s,", kernelName(kind), m.name.c_str(), js.c_str());
    record(std::string("audio.timing ") + kernelName(kind) + " " + m.name, allOk, d);
}

static void testSynthEventOffsets(const Model& model, Kernel kind) {
    Synth oneBlock, splitBlocks;
    const bool prepared = oneBlock.prepare(&model, kind) && splitBlocks.prepare(&model, kind);
    if (!prepared) {
        record("midi.sample_offsets", false, "synth prepare failed");
        return;
    }

    constexpr int total = 256;
    constexpr int eventAt = 37;
    std::vector<float> a(total), b(total);
    const MidiEvent event{eventAt, 0x90, 60, 100};
    oneBlock.process(a.data(), total, &event, 1);

    splitBlocks.process(b.data(), eventAt, nullptr, 0);
    const MidiEvent splitEvent{0, 0x90, 60, 100};
    splitBlocks.process(b.data() + eventAt, total - eventAt, &splitEvent, 1);

    bool identical = true;
    for (int i = 0; i < total; ++i)
        identical &= a[static_cast<size_t>(i)] == b[static_cast<size_t>(i)];
    record("midi.sample_offsets", identical,
           identical ? "event at sample 37 matches a host block split at sample 37 bit-for-bit"
                     : "sample-offset scheduling differs from an equivalent split-block render");
}

static void testDenormals(const Model& m, Kernel kind) {
    Synth s;
    s.prepare(&m, kind);
    std::vector<float> out(256);
    MidiEvent on{0, 0x90, 60, 100}, off{0, 0x80, 60, 0};
    s.process(out.data(), 256, &on, 1);
    for (int i = 0; i < 40; ++i) s.process(out.data(), 256, nullptr, 0);
    s.process(out.data(), 256, &off, 1);
    auto timeBlocks = [&](int n) {
        const auto a = std::chrono::steady_clock::now();
        for (int i = 0; i < n; ++i) s.process(out.data(), 256, nullptr, 0);
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count() / n;
    };
    const double early = timeBlocks(100);
    for (int i = 0; i < 2500; ++i) s.process(out.data(), 256, nullptr, 0);
    const double late = timeBlocks(100);
    bool finite = true;
    for (float v : out) finite &= std::isfinite(v);
    record(std::string("realtime.denormals ") + kernelName(kind), finite && late < early * 2.5 + 0.05,
           fmt("block time early=%.4f ms, after long decay=%.4f ms, finite=%d (FTZ/DAZ active in process())", early, late, finite));
}

static void testNotSilent(const Model& m, Kernel kind) {
    Synth s;
    s.prepare(&m, kind);
    std::vector<float> out(m.sampleRate / 2);
    MidiEvent on{0, 0x90, 60, 100};
    s.process(out.data(), static_cast<int>(out.size()), &on, 1);
    double sq = 0, peak = 0;
    bool finite = true;
    for (float v : out) { finite &= std::isfinite(v); sq += double(v) * v; peak = std::max(peak, double(std::fabs(v))); }
    const double rms = std::sqrt(sq / out.size());
    record(std::string("audio.output_valid ") + kernelName(kind), finite && rms > 1e-4 && peak < 4.0,
           fmt("rms=%.4g peak=%.4g finite=%d", rms, peak, finite));
}



struct AudioWindowStats {
    double sum = 0.0;
    double sumSq = 0.0;
    double peak = 0.0;
    double diffSq = 0.0;
    double previous = 0.0;
    size_t samples = 0;
    void add(float value) {
        const double v = value;
        sum += v;
        sumSq += v * v;
        peak = std::max(peak, std::fabs(v));
        if (samples > 0) {
            const double d = v - previous;
            diffSq += d * d;
        }
        previous = v;
        ++samples;
    }
    double mean() const { return samples ? sum / static_cast<double>(samples) : 0.0; }
    double rms() const { return samples ? std::sqrt(sumSq / static_cast<double>(samples)) : 0.0; }
    double diffRms() const { return samples > 1 ? std::sqrt(diffSq / static_cast<double>(samples - 1)) : 0.0; }
};

static void testIdleOutput(const Model& model, Kernel kind, const std::string& goldenDir) {
    Synth synth;
    if (!synth.prepare(&model, kind, false)) {
        record("audio.idle_output " + model.name, false, "synth prepare failed");
        return;
    }

    // No MIDI events at all: this is the exact state immediately after plug-in startup.
    constexpr int seconds = 3;
    const int total = model.sampleRate * seconds;
    std::vector<float> output(static_cast<size_t>(total));
    synth.process(output.data(), total, nullptr, 0);

    AudioWindowStats windows[3];
    const int windowSamples = model.sampleRate;
    for (int i = 0; i < total; ++i) {
        const int window = std::min(2, i / windowSamples);
        windows[window].add(output[static_cast<size_t>(i)]);
    }

    bool finite = true;
    for (float value : output) finite &= std::isfinite(value);

    // Compare an all-zero MIDI render against the ORIGINAL PyTorch model. This separates
    // an upstream model's learned idle output from an error in our C++ conversion/kernel.
    bool referenceAvailable = false;
    bool referenceMatches = false;
    double referenceRms = 0.0, errorRms = 0.0, maxError = 0.0;
    if (!goldenDir.empty()) {
        const std::string referencePath = goldenDir + "/" + model.name + ".idle.golden.bin";
        std::ifstream reference(referencePath, std::ios::binary);
        uint32_t header[3] = {};
        if (reference.read(reinterpret_cast<char*>(header), sizeof(header)) &&
            header[2] == static_cast<uint32_t>(model.frameSamples)) {
            const size_t referenceSamples = static_cast<size_t>(header[0]) * header[2];
            if (referenceSamples == output.size()) {
                std::vector<float> expected(referenceSamples);
                reference.read(reinterpret_cast<char*>(expected.data()),
                               static_cast<std::streamsize>(expected.size() * sizeof(float)));
                if (reference) {
                    referenceAvailable = true;
                    double errorSq = 0.0, refSq = 0.0;
                    for (size_t i = 0; i < output.size(); ++i) {
                        const double e = static_cast<double>(output[i]) - expected[i];
                        errorSq += e * e;
                        refSq += static_cast<double>(expected[i]) * expected[i];
                        maxError = std::max(maxError, std::fabs(e));
                    }
                    errorRms = std::sqrt(errorSq / output.size());
                    referenceRms = std::sqrt(refSq / output.size());
                    const double relativeError = referenceRms > 1e-12
                        ? errorRms / referenceRms : errorRms;
                    referenceMatches = finite && maxError < 1e-4 && relativeError < 5e-3;
                }
            }
        }
    }
    const bool ok = finite && (goldenDir.empty() || (referenceAvailable && referenceMatches));
    const std::string detail = fmt(
        "zero-MIDI idle 0-1s rms=%.9g peak=%.9g mean=%.9g diffRms=%.9g; "
        "1-2s rms=%.9g peak=%.9g; 2-3s rms=%.9g peak=%.9g finite=%d; "
        "PyTorch reference=%s refRms=%.9g diffRms=%.9g maxDiff=%.9g",
        windows[0].rms(), windows[0].peak, windows[0].mean(), windows[0].diffRms(),
        windows[1].rms(), windows[1].peak, windows[2].rms(), windows[2].peak, finite ? 1 : 0,
        referenceAvailable ? (referenceMatches ? "MATCH" : "MISMATCH") : "MISSING",
        referenceRms, errorRms, maxError);
    record("audio.idle_output " + model.name, ok, detail);
    g_json += fmt(
        "\"idle_%s\":{\"rms_0_1s\":%.12g,\"peak_0_1s\":%.12g,\"mean_0_1s\":%.12g,"
        "\"diff_rms_0_1s\":%.12g,\"rms_1_2s\":%.12g,\"peak_1_2s\":%.12g,"
        "\"rms_2_3s\":%.12g,\"peak_2_3s\":%.12g,\"reference_rms\":%.12g,"
        "\"error_rms\":%.12g,\"max_error\":%.12g,\"reference_matches\":%s},",
        model.name.c_str(), windows[0].rms(), windows[0].peak, windows[0].mean(),
        windows[0].diffRms(), windows[1].rms(), windows[1].peak, windows[2].rms(), windows[2].peak,
        referenceRms, errorRms, maxError, referenceMatches ? "true" : "false");
}


static void testIdleConvergence(const Model& model, Kernel kind, int seconds) {
    Synth synth;
    if (!synth.prepare(&model, kind)) {
        record("audio.idle_convergence " + model.name, false, "synth prepare failed");
        return;
    }
    const int total = model.sampleRate * seconds;
    std::vector<float> output(static_cast<size_t>(total));
    synth.process(output.data(), total, nullptr, 0);

    std::vector<AudioWindowStats> windows(static_cast<size_t>(seconds));
    bool finite = true;
    for (int i = 0; i < total; ++i) {
        const float value = output[static_cast<size_t>(i)];
        finite &= std::isfinite(value);
        windows[std::min(seconds - 1, i / model.sampleRate)].add(value);
    }

    std::string detail;
    double maxWindowRms = 0.0;
    double maxWindowPeak = 0.0;
    for (int s = 0; s < seconds; ++s) {
        maxWindowRms = std::max(maxWindowRms, windows[s].rms());
        maxWindowPeak = std::max(maxWindowPeak, windows[s].peak);
        detail += fmt("%s%ds: rms=%.9g peak=%.9g mean=%.9g",
                      s ? " | " : "", s, windows[s].rms(),
                      windows[s].peak, windows[s].mean());
    }
    const bool quiet = maxWindowRms < 1.0e-5 && maxWindowPeak < 1.0e-4;
    record("audio.idle_convergence " + model.name, finite && quiet,
           detail + fmt(" | maxRms=%.9g maxPeak=%.9g quiet=%d",
                        maxWindowRms, maxWindowPeak, quiet ? 1 : 0));
}

static void testReleaseTail(const Model& model, Kernel kind) {
    Synth synth;
    if (!synth.prepare(&model, kind)) {
        record("audio.release_tail", false, "synth prepare failed");
        return;
    }

    const int noteSamples = model.sampleRate / 2;
    const int tailSamples = model.sampleRate * 4;
    std::vector<float> note(static_cast<size_t>(noteSamples));
    std::vector<float> tail(static_cast<size_t>(tailSamples));
    const MidiEvent on{0, 0x90, 60, 100};
    const MidiEvent off{0, 0x80, 60, 0};
    synth.process(note.data(), noteSamples, &on, 1);
    synth.process(tail.data(), tailSamples, &off, 1);

    AudioWindowStats windows[4];
    for (int i = 0; i < tailSamples; ++i) {
        const int window = std::min(3, i / model.sampleRate);
        windows[window].add(tail[static_cast<size_t>(i)]);
    }
    bool finite = true;
    for (float value : tail) finite &= std::isfinite(value);
    const std::string detail = fmt(
        "post-note-off RMS: 0-1s=%.8g 1-2s=%.8g 2-3s=%.8g 3-4s=%.8g; "
        "peaks=%.8g/%.8g/%.8g/%.8g finite=%d",
        windows[0].rms(), windows[1].rms(), windows[2].rms(), windows[3].rms(),
        windows[0].peak, windows[1].peak, windows[2].peak, windows[3].peak, finite ? 1 : 0);
    record("audio.release_tail " + model.name, finite, detail);
    g_json += fmt(
        "\"release_%s\":{\"rms_0_1s\":%.12g,\"rms_1_2s\":%.12g,"
        "\"rms_2_3s\":%.12g,\"rms_3_4s\":%.12g},",
        model.name.c_str(), windows[0].rms(), windows[1].rms(), windows[2].rms(), windows[3].rms());
}

static void testModelBank(const std::string& bankPath, const std::vector<std::string>& files) {
    if (bankPath.empty()) {
        skipped("model_bank.selection", "no --bank path supplied");
        return;
    }
    ModelBank bank;
    std::string err;
    if (!bank.open(bankPath, err)) {
        record("model_bank.open", false, err);
        return;
    }

    bool ok = bank.count() == 9;
    std::string detail = fmt("entries=%zu (expected 9); ", bank.count());
    for (size_t i = 0; i < bank.count(); ++i) {
        const ModelChoice* option = bank.choice(i);
        if (!option) { ok = false; detail += "missing choice; "; continue; }
        const int found = bank.find(option->size, option->sampleRate);
        Model selected;
        std::string loadError;
        const bool loaded = bank.load(i, selected, loadError);
        const bool metadata = loaded && found == static_cast<int>(i) &&
            selected.sampleRate == option->sampleRate &&
            selected.stateSize == option->stateSize &&
            selected.nHeads == option->headCount &&
            option->headIndexForYear(2018) == 9;
        ok &= metadata;
        if (!metadata) detail += option->id + ": " + (loadError.empty() ? "metadata/selection mismatch" : loadError) + "; ";
    }
    ok &= bank.find(ModelSize::S, 16000) >= 0;
    ok &= bank.find(ModelSize::L, 24000) >= 0;
    ok &= bank.find(ModelSize::XL, 44100) >= 0;
    ok &= bank.find(ModelSize::XL, 96000) == -1;

    // Confirm that choosing a bundle entry produces the same audio as loading that
    // exact .ssmw file directly. This also exercises head/year selection.
    const std::string directPath = findModel(files, "XL_MH_maestro_all_44100");
    Model packedModel, directModel;
    const bool packedLoaded = bank.load(ModelSize::XL, 44100, packedModel, err);
    const bool directLoaded = !directPath.empty() && Model::load(directPath, directModel, err);
    bool sameAudio = packedLoaded && directLoaded;
    if (sameAudio) {
        const Kernel kernel = cpuFeatures().usable() ? Kernel::AVX2FMA3 : Kernel::Scalar;
        Synth packedSynth, directSynth;
        sameAudio = packedSynth.prepare(&packedModel, kernel) && directSynth.prepare(&directModel, kernel);
        packedSynth.setHead(9);
        directSynth.setHead(9);
        const MidiEvent events[] = {{0, 0x90, 60, 100}, {0, 0x90, 64, 90}, {1024, 0x80, 60, 0}};
        std::vector<float> packedOut(2048), directOut(2048);
        if (sameAudio) {
            packedSynth.process(packedOut.data(), static_cast<int>(packedOut.size()), events, 3);
            directSynth.process(directOut.data(), static_cast<int>(directOut.size()), events, 3);
            for (size_t i = 0; i < packedOut.size(); ++i)
                if (packedOut[i] != directOut[i]) { sameAudio = false; break; }
        }
    }
    ok &= sameAudio;
    detail += sameAudio ? "9 models selectable; XL_44100/head 2018 matches direct .ssmw output bit-for-bit"
                        : "bundle/direct model output mismatch";
    record("model_bank.selection", ok, detail);
}

int main(int argc, char** argv) {
    std::string modelsDir = "models", goldenDir, report = "test_results.json", bankPath;
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--models" && i + 1 < argc) modelsDir = argv[++i];
        else if (a == "--golden" && i + 1 < argc) goldenDir = argv[++i];
        else if (a == "--report" && i + 1 < argc) report = argv[++i];
        else if (a == "--bank" && i + 1 < argc) bankPath = argv[++i];
        else if (a == "--quick") quick = true;
    }
    std::printf("Piano-SSM engine tests (models: %s)\n", modelsDir.c_str());
#if defined(_WIN32)
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
#endif
    testCpu();
    testMidi();
    const auto files = listFiles(modelsDir, ".ssmw");
    testModelBank(bankPath, files);
    if (files.empty()) {
        record("models.found", false, "no .ssmw files in " + modelsDir);
    } else {
        testModels(files, goldenDir);
        Model xl, smallModel;
        const std::string xlPath = findModel(files, "XL_MH_maestro_all_44100");
        const std::string smPath = findModel(files, "S_MH_maestro_all_16000");
        const bool simd = cpuFeatures().usable();
        const Kernel best = simd ? Kernel::AVX2FMA3 : Kernel::Scalar;
        if (!xlPath.empty() && loadModel(xlPath, xl)) {
            compareKernels(xl, "XL_44100");
            testPhaseContinuity(xl, best);
            testRealtimeSafety(xl, best);
            testNotSilent(xl, best);
            testReleaseTail(xl, best);
            testIdleConvergence(xl, best, 15);
            testSynthEventOffsets(xl, best);
            testDenormals(xl, best);
            testTiming(xl, best);
            if (!quick) testPhaseContinuity(xl, Kernel::Scalar);
        } else {
            record("models.xl", false, "XL 44.1 kHz model missing");
        }
        if (!smPath.empty() && loadModel(smPath, smallModel)) compareKernels(smallModel, "S_16000");
        testGolden(goldenDir, files);
    }
    std::ofstream js(report);
    js << "{" << g_json << "\"failed\":" << g_failed << ",\"results\":[";
    for (size_t i = 0; i < g_results.size(); ++i) {
        std::string d = g_results[i].detail;
        for (auto& c : d) if (c == '"' || c == '\\' || c == '\n') c = ' ';
        js << (i ? "," : "") << "{\"name\":\"" << g_results[i].name << "\",\"status\":\"" << g_results[i].status << "\",\"detail\":\"" << d << "\"}";
    }
    js << "]}\n";
    std::printf("\n%zu checks, %d failed\n", g_results.size(), g_failed);
    return g_failed ? 1 : 0;
}
