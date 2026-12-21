#pragma once
#include <cstdint>

#include "ssm_model.h"

namespace pssm {

// Allocation-free, per-channel MIDI 1.0 state for the 88-key Piano-SSM input.
// The model accepts one velocity value per key; channel expression is therefore
// folded into the key velocity, with the strongest active channel winning.
class MidiState {
public:
    static constexpr int kChannels = 16;
    static constexpr float kSoftScale = 0.8f;
    static constexpr uint16_t kDefaultChannelVolume14 = static_cast<uint16_t>((100u << 7) | 127u);
    static constexpr uint16_t kDefaultExpression14 = 16383u;

    MidiState() { reset(); }

    void reset();
    void noteOn(int ch, int note, int velocity);
    void noteOff(int ch, int note);
    void controlChange(int ch, int cc, int value);
    bool handleMessage(uint8_t status, uint8_t d1, uint8_t d2);

    void snapshot(float* u88) const;

    bool sustainPedal(int ch) const { return ch_[ch & 15].sustainOn; }
    bool sostenutoPedal(int ch) const { return ch_[ch & 15].sostenutoOn; }
    bool softPedal(int ch) const { return ch_[ch & 15].softOn; }
    bool keyDown(int ch, int note) const { return ch_[ch & 15].down[note & 127]; }
    bool keyActive(int note) const;
    int activeKeys() const;

    uint16_t pitchBend(int ch) const { return ch_[ch & 15].pitchBend; }
    uint8_t channelPressure(int ch) const { return ch_[ch & 15].channelPressure; }
    uint8_t polyPressure(int ch, int note) const { return ch_[ch & 15].polyPressure[note & 127]; }
    uint8_t program(int ch) const { return ch_[ch & 15].program; }
    uint16_t bankSelect(int ch) const { return ch_[ch & 15].bank14; }
    uint16_t channelVolume(int ch) const { return ch_[ch & 15].volume14; }
    uint16_t channelExpression(int ch) const { return ch_[ch & 15].expression14; }

private:
    struct Channel {
        bool down[128]{};
        bool held[128]{};
        uint8_t downCount[128]{}; // overlapping Note On instances for the same channel/key
        uint8_t heldCount[128]{}; // released instances retained by sustain
        bool latched[128]{};
        float vel[128]{};
        uint8_t polyPressure[128]{};
        uint8_t channelPressure = 0;
        uint8_t program = 0;
        uint16_t bank14 = 0;
        uint16_t pitchBend = 8192;
        uint16_t volume14 = kDefaultChannelVolume14; // MIDI default CC7=100, LSB=127
        uint16_t expression14 = kDefaultExpression14; // MIDI default CC11=127
        bool sustainOn = false;
        bool sostenutoOn = false;
        bool softOn = false;
    };

    static void clearNotes(Channel& c) noexcept;
    static void resetControllers(Channel& c, bool keepDown) noexcept;
    static uint16_t combine14(uint8_t msb, uint8_t lsb) noexcept;
    Channel ch_[kChannels];
};

}  // namespace pssm
