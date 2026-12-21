#include "midi_state.h"

#include <algorithm>
#include <cstring>

namespace pssm {

uint16_t MidiState::combine14(uint8_t msb, uint8_t lsb) noexcept {
    const uint16_t hi = static_cast<uint16_t>(std::min<uint8_t>(msb, 127));
    const uint16_t lo = static_cast<uint16_t>(std::min<uint8_t>(lsb, 127));
    return static_cast<uint16_t>((hi << 7) | lo);
}

void MidiState::clearNotes(Channel& c) noexcept {
    std::memset(c.down, 0, sizeof(c.down));
    std::memset(c.held, 0, sizeof(c.held));
    std::memset(c.downCount, 0, sizeof(c.downCount));
    std::memset(c.heldCount, 0, sizeof(c.heldCount));
    std::memset(c.latched, 0, sizeof(c.latched));
    std::memset(c.vel, 0, sizeof(c.vel));
    std::memset(c.polyPressure, 0, sizeof(c.polyPressure));
}

void MidiState::resetControllers(Channel& c, bool keepDown) noexcept {
    std::memset(c.held, 0, sizeof(c.held));
    std::memset(c.heldCount, 0, sizeof(c.heldCount));
    std::memset(c.latched, 0, sizeof(c.latched));
    if (!keepDown) clearNotes(c);
    c.sustainOn = false;
    c.sostenutoOn = false;
    c.softOn = false;
    c.channelPressure = 0;
    c.pitchBend = 8192;
    c.volume14 = kDefaultChannelVolume14;
    c.expression14 = kDefaultExpression14;
    if (!keepDown) c.program = 0;
}

void MidiState::reset() {
    for (auto& c : ch_) {
        c = Channel{};
    }
}

void MidiState::noteOn(int ch, int note, int velocity) {
    if (note < 0 || note > 127) return;
    if (velocity <= 0) {
        noteOff(ch, note);
        return;
    }

    Channel& c = ch_[ch & 15];
    velocity = std::min(velocity, 127);
    const float v = static_cast<float>(velocity) / 127.0f;
    c.vel[note] = c.softOn ? v * kSoftScale : v;
    if (c.downCount[note] < 255) ++c.downCount[note];
    c.down[note] = c.downCount[note] != 0;
}

void MidiState::noteOff(int ch, int note) {
    if (note < 0 || note > 127) return;
    Channel& c = ch_[ch & 15];
    if (c.downCount[note] == 0) return;

    --c.downCount[note];
    c.down[note] = c.downCount[note] != 0;
    if (c.sustainOn) {
        if (c.heldCount[note] < 255) ++c.heldCount[note];
        c.held[note] = c.heldCount[note] != 0;
    }
}

void MidiState::controlChange(int chIn, int cc, int value) {
    Channel& c = ch_[chIn & 15];
    value = std::max(0, std::min(value, 127));

    switch (cc) {
        case 0:  c.bank14 = combine14(static_cast<uint8_t>(value), static_cast<uint8_t>(c.bank14 & 0x7f)); break;
        case 32: c.bank14 = combine14(static_cast<uint8_t>(c.bank14 >> 7), static_cast<uint8_t>(value)); break;
        case 7:  c.volume14 = combine14(static_cast<uint8_t>(value), static_cast<uint8_t>(c.volume14 & 0x7f)); break;
        case 39: c.volume14 = combine14(static_cast<uint8_t>(c.volume14 >> 7), static_cast<uint8_t>(value)); break;
        case 11: c.expression14 = combine14(static_cast<uint8_t>(value), static_cast<uint8_t>(c.expression14 & 0x7f)); break;
        case 43: c.expression14 = combine14(static_cast<uint8_t>(c.expression14 >> 7), static_cast<uint8_t>(value)); break;
        case 64: {
            const bool on = value >= 64;
            if (c.sustainOn && !on) {
                std::memset(c.held, 0, sizeof(c.held));
                std::memset(c.heldCount, 0, sizeof(c.heldCount));
            }
            c.sustainOn = on;
            break;
        }
        case 66: {
            const bool on = value >= 64;
            if (on && !c.sostenutoOn) {
                for (int n = 0; n < 128; ++n) c.latched[n] = c.down[n];
            } else if (!on && c.sostenutoOn) {
                std::memset(c.latched, 0, sizeof(c.latched));
            }
            c.sostenutoOn = on;
            break;
        }
        case 67:
            c.softOn = value >= 64;
            break;
        case 120: // All Sound Off: clear this channel's active key contribution immediately.
            clearNotes(c);
            break;
        case 121: // Reset All Controllers. Physically held keys remain down.
            resetControllers(c, true);
            break;
        case 123: // All Notes Off is equivalent to note-off and obeys sustain/sostenuto.
        case 124: case 125: case 126: case 127: // Channel-mode changes also terminate current notes.
            for (int n = 0; n < 128; ++n) {
                const uint16_t count = c.downCount[n];
                if (count == 0) continue;
                c.downCount[n] = 0;
                c.down[n] = false;
                if (c.sustainOn) {
                    const uint16_t held = static_cast<uint16_t>(c.heldCount[n]) + count;
                    c.heldCount[n] = static_cast<uint8_t>(std::min<uint16_t>(held, 255));
                    c.held[n] = c.heldCount[n] != 0;
                }
            }
            break;
        default:
            break;
    }
}

bool MidiState::handleMessage(uint8_t status, uint8_t d1, uint8_t d2) {
    if (status < 0x80 || status >= 0xf0) return false;

    const int ch = status & 0x0f;
    const uint8_t type = status & 0xf0;
    d1 &= 0x7f;
    d2 &= 0x7f;
    Channel& c = ch_[ch];

    switch (type) {
        case 0x80: noteOff(ch, d1); return true;
        case 0x90: noteOn(ch, d1, d2); return true;
        case 0xa0: c.polyPressure[d1] = d2; return true;
        case 0xb0: controlChange(ch, d1, d2); return true;
        case 0xc0: c.program = d1; return true;
        case 0xd0: c.channelPressure = d1; return true;
        case 0xe0: c.pitchBend = static_cast<uint16_t>(d1 | (static_cast<uint16_t>(d2) << 7)); return true;
        default: return false;
    }
}

bool MidiState::keyActive(int note) const {
    if (note < 0 || note > 127) return false;
    for (const auto& c : ch_)
        if (c.down[note] || c.held[note] || c.latched[note]) return true;
    return false;
}

void MidiState::snapshot(float* u88) const {
    if (u88 == nullptr) return;
    for (int k = 0; k < kKeys; ++k) {
        const int note = k + 21;
        float best = 0.0f;
        for (const auto& c : ch_) {
            if ((c.down[note] || c.held[note] || c.latched[note]) && c.vel[note] > best)
                best = c.vel[note];
        }
        u88[k] = best;
    }
}

int MidiState::activeKeys() const {
    int n = 0;
    for (int k = 0; k < kKeys; ++k)
        n += keyActive(k + 21) ? 1 : 0;
    return n;
}

}  // namespace pssm
