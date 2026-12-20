#include "midi_state.h"

#include <cstring>

namespace pssm {

void MidiState::clearChannel(Channel& c, bool keepDown) {
    if (!keepDown) std::memset(c.down, 0, sizeof(c.down));
    std::memset(c.held, 0, sizeof(c.held));
    std::memset(c.latched, 0, sizeof(c.latched));
    if (!keepDown) std::memset(c.vel, 0, sizeof(c.vel));
    c.sustainOn = c.sostenutoOn = c.softOn = false;
}

void MidiState::reset() {
    for (auto& c : ch_) {
        std::memset(&c, 0, sizeof(c));
    }
}

void MidiState::noteOn(int ch, int note, int velocity) {
    if (note < 0 || note > 127) return;
    if (velocity <= 0) { noteOff(ch, note); return; }
    Channel& c = ch_[ch & 15];
    if (velocity > 127) velocity = 127;
    const float v = static_cast<float>(velocity) / 127.0f;
    c.vel[note] = c.softOn ? v * kSoftScale : v;
    c.down[note] = true;
    c.held[note] = false;  // re-struck: no longer merely held by the damper pedal
}

void MidiState::noteOff(int ch, int note) {
    if (note < 0 || note > 127) return;
    Channel& c = ch_[ch & 15];
    if (!c.down[note]) return;
    c.down[note] = false;
    if (c.sustainOn) c.held[note] = true;
}

void MidiState::controlChange(int chIn, int cc, int value) {
    Channel& c = ch_[chIn & 15];
    switch (cc) {
        case 64: {  // sustain
            const bool on = value >= 64;
            if (c.sustainOn && !on) std::memset(c.held, 0, sizeof(c.held));
            c.sustainOn = on;
            break;
        }
        case 66: {  // sostenuto: remember the keys that are down right now
            const bool on = value >= 64;
            if (on && !c.sostenutoOn) {
                for (int n = 0; n < 128; ++n) c.latched[n] = c.down[n];
            } else if (!on && c.sostenutoOn) {
                std::memset(c.latched, 0, sizeof(c.latched));
            }
            c.sostenutoOn = on;
            break;
        }
        case 67:  // soft pedal
            c.softOn = value >= 64;
            break;
        case 120:  // all sound off
        case 123:  // all notes off
            std::memset(c.down, 0, sizeof(c.down));
            std::memset(c.held, 0, sizeof(c.held));
            std::memset(c.latched, 0, sizeof(c.latched));
            break;
        case 121:  // reset all controllers: pedals up, keys that are physically down stay down
            clearChannel(c, true);
            break;
        default:
            break;
    }
}

bool MidiState::handleMessage(uint8_t status, uint8_t d1, uint8_t d2) {
    const int ch = status & 0x0F;
    switch (status & 0xF0) {
        case 0x90: noteOn(ch, d1, d2); return true;
        case 0x80: noteOff(ch, d1); return true;
        case 0xB0: controlChange(ch, d1, d2); return true;
        default: return false;
    }
}

bool MidiState::keyActive(int note) const {
    for (const auto& c : ch_)
        if (c.down[note] || c.held[note] || c.latched[note]) return true;
    return false;
}

void MidiState::snapshot(float* u88) const {
    for (int k = 0; k < kKeys; ++k) {
        const int note = k + 21;
        float best = 0.f;
        for (const auto& c : ch_) {
            if ((c.down[note] || c.held[note] || c.latched[note]) && c.vel[note] > best) best = c.vel[note];
        }
        u88[k] = best;
    }
}

int MidiState::activeKeys() const {
    int n = 0;
    for (int k = 0; k < kKeys; ++k) n += keyActive(k + 21) ? 1 : 0;
    return n;
}

}  // namespace pssm
