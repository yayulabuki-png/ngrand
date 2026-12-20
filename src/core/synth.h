#pragma once
#include "midi_state.h"
#include "ssm_net.h"

namespace pssm {

struct MidiEvent {
    int sampleOffset = 0;  // position inside the current block, events must be sorted ascending
    uint8_t status = 0, data1 = 0, data2 = 0;
};

// Real-time safe synthesiser core shared by a Standalone host and a VST3 / CLAP / AU wrapper:
// MIDI events -> MidiState -> 88-channel input, latched once per control frame (zero-order hold,
// frameSamples audio samples per frame, integer phase counter that survives buffer boundaries) -> SsmNet.
class Synth {
public:
    bool prepare(const Model* model, Kernel kernel, bool initialiseSilentSteadyState = true);
    void reset();
    void resetMidi() { midi_.reset(); }  // reset keys/pedals only; tails keep decaying

    void setHead(int head);
    int head() const { return head_; }

    // Renders numSamples of de-normalised output. Events must be sorted by sampleOffset.
    // Never allocates, never locks.
    void process(float* out, int numSamples, const MidiEvent* events, int numEvents);

    const MidiState& midi() const { return midi_; }
    const SsmNet& net() const { return net_; }
    SsmNet& net() { return net_; }
    int framePhase() const { return framePos_; }
    uint64_t framesProcessed() const { return frames_; }

private:
    const Model* model_ = nullptr;
    SsmNet net_;
    MidiState midi_;
    int head_ = 3;
    bool initialiseSilentSteadyState_ = true;
    float idleRawBaseline_ = 0.0f;
    int framePos_ = 0;
    uint64_t frames_ = 0;
    float u_[96] = {};
    float raw_[kMaxChunk] = {};
};

}  // namespace pssm
