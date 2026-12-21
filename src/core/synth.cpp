#include "synth.h"

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <xmmintrin.h>
#define PSSM_X86 1
#endif

namespace pssm {

namespace {
// Flush-to-zero / denormals-are-zero for the duration of a process() call (restored afterwards).
struct DenormalGuard {
#ifdef PSSM_X86
    unsigned saved;
    DenormalGuard() : saved(_mm_getcsr()) { _mm_setcsr(saved | 0x8040u); }
    ~DenormalGuard() { _mm_setcsr(saved); }
#endif
};
}  // namespace

bool Synth::prepare(const Model* model, Kernel kernel, bool initialiseSilentSteadyState) {
    if (!model) return false;
    model_ = model;
    initialiseSilentSteadyState_ = initialiseSilentSteadyState;
    if (!net_.init(model, kernel)) return false;
    if (head_ >= model->nHeads) head_ = model->nHeads - 1;
    reset();
    return true;
}

void Synth::reset() {
    if (initialiseSilentSteadyState_) {
        net_.resetToZeroInputSteadyState();
        idleRawBaseline_ = net_.zeroInputOutput(head_);
    } else {
        net_.reset();
        idleRawBaseline_ = 0.0f;
    }
    midi_.reset();
    framePos_ = 0;
    frames_ = 0;
}

void Synth::setHead(int head) {
    if (!model_) return;
    head_ = head < 0 ? 0 : (head >= model_->nHeads ? model_->nHeads - 1 : head);
    idleRawBaseline_ = initialiseSilentSteadyState_ ? net_.zeroInputOutput(head_) : 0.0f;
}

void Synth::process(float* out, int numSamples, const MidiEvent* events, int numEvents) {
    if (!model_ || !out || numSamples <= 0) {
        // Keep MIDI state current even when the caller intentionally renders no samples.
        for (int i = 0; i < numEvents; ++i)
            midi_.handleMessage(events[i].status, events[i].data1, events[i].data2);
        return;
    }

    DenormalGuard guard;
    const int frame = model_->frameSamples;
    const float mean = model_->audioMean, stdv = model_->audioStd;
    int pos = 0, ei = 0;
    int pendingSamples = 0;
    int pendingStart = 0;

    // Flush a bounded batch only after collecting samples across one or more MIDI
    // control frames. Each sample retains the exact B*u+b projection from its frame.
    auto flushPending = [&]() {
        if (pendingSamples <= 0)
            return;
        net_.runBuffered(pendingSamples, head_, raw_);
        if (initialiseSilentSteadyState_) {
            for (int i = 0; i < pendingSamples; ++i)
                out[pendingStart + i] = (raw_[i] - idleRawBaseline_) * stdv;
        } else {
            for (int i = 0; i < pendingSamples; ++i)
                out[pendingStart + i] = raw_[i] * stdv + mean;
        }
        pendingSamples = 0;
    };

    while (pos < numSamples) {
        // Apply events at their exact sample offsets. The model input is latched only at
        // control-frame boundaries, so events between boundaries take effect at the next
        // beginFrame() without being postponed to the end of the host's entire audio block.
        while (ei < numEvents && events[ei].sampleOffset <= pos) {
            midi_.handleMessage(events[ei].status, events[ei].data1, events[ei].data2);
            ++ei;
        }

        if (framePos_ == 0) {
            midi_.snapshot(u_);
            net_.beginFrame(u_);
            ++frames_;
        }

        int chunk = frame - framePos_;
        if (chunk > numSamples - pos) chunk = numSamples - pos;
        const int batchRemaining = kMaxChunk - pendingSamples;
        if (chunk > batchRemaining) chunk = batchRemaining;

        // Stop exactly at the next MIDI event so the event is applied before its sample.
        if (ei < numEvents) {
            const int untilEvent = events[ei].sampleOffset - pos;
            if (untilEvent > 0 && untilEvent < chunk) chunk = untilEvent;
        }

        if (chunk <= 0) {
            if (pendingSamples == kMaxChunk)
                flushPending();
            continue;
        }

        if (pendingSamples == 0)
            pendingStart = pos;
        net_.appendFrameSamples(pendingSamples, chunk);
        pendingSamples += chunk;

        framePos_ += chunk;
        if (framePos_ == frame) framePos_ = 0;
        pos += chunk;

        if (pendingSamples == kMaxChunk)
            flushPending();
    }
    flushPending();

    // Events exactly at numSamples belong to the next block; recording their state here
    // makes them available at the next sample-zero control boundary.
    while (ei < numEvents) {
        midi_.handleMessage(events[ei].status, events[ei].data1, events[ei].data2);
        ++ei;
    }
}

}  // namespace pssm
