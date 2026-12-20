#pragma once
#include <cstdint>

#include "ssm_model.h"

namespace pssm {

// MIDI note / pedal state machine. Converts MIDI into the 88-channel key input of Piano-SSM.
// The model has NO pedal channel: sustain (CC64) and sostenuto (CC66) are realised here by extending how
// long a key stays active in the model input; soft pedal (CC67) scales the velocity of new notes.
// No allocation, no locks: safe to use on the audio thread.
class MidiState {
public:
    static constexpr int kChannels = 16;
    static constexpr float kSoftScale = 0.8f;  // velocity factor for notes struck while CC67 >= 64

    MidiState() { reset(); }

    // GUI "MIDI RESET": release every key, clear pedals. Does not touch the synth's recurrent state, so natural tails decay.
    void reset();

    void noteOn(int ch, int note, int velocity);
    void noteOff(int ch, int note);
    void controlChange(int ch, int cc, int value);
    // Raw 3-byte channel message (status, data1, data2). Returns true if it changed any state.
    bool handleMessage(uint8_t status, uint8_t d1, uint8_t d2);

    // Model input: velocity/127 for every active key (21..108), 0 otherwise.
    void snapshot(float* u88) const;

    bool sustainPedal(int ch) const { return ch_[ch & 15].sustainOn; }
    bool sostenutoPedal(int ch) const { return ch_[ch & 15].sostenutoOn; }
    bool softPedal(int ch) const { return ch_[ch & 15].softOn; }
    bool keyDown(int ch, int note) const { return ch_[ch & 15].down[note & 127]; }
    bool keyActive(int note) const;
    int activeKeys() const;  // keys currently feeding the model (down, sustained or sostenuto-latched)

private:
    struct Channel {
        bool down[128];
        bool held[128];    // released while the sustain pedal was down
        bool latched[128]; // sostenuto latch
        float vel[128];    // velocity/127 (soft-pedal scaling already applied)
        bool sustainOn, sostenutoOn, softOn;
    };
    static void clearChannel(Channel& c, bool keepDown);
    Channel ch_[kChannels];
};

}  // namespace pssm
