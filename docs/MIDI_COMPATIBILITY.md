# MIDI input and performance compatibility

**Implementation revision:** development on `feature/model-bank-selection` after audio-noise validation.  
**Scope:** MIDI 1.0 channel-voice input for the Piano-SSM 88-key model.  
**Important:** This is a single-instrument, 88-key neural audio model, not a general-purpose multi-timbral sample synthesizer. MIDI messages can be parsed and tracked even when the trained model has no input with which to render that dimension.

## 1. User-interface changes

The editor is being redesigned as a dark studio-console layout rather than the former compact panel:

- A wide horizontal master-output fader replaces the small rotary knob. It displays decibels, supports fine steps, scroll-wheel adjustment and double-click reset to 0 dB; -60 dB is the mute endpoint.
- Model bank, model size, engine rate, year head and MIDI input channel have dedicated controls.
- MIDI channel input can be set to **OMNI** or any one of the 16 MIDI channels.
- The virtual keyboard covers the full piano range A0–C8 (MIDI notes 21–108), rather than a short three-octave section.
- A live status panel displays host/model rates, most recent channel-voice message, active key count, output peak, real-time load, plug-in latency, late-callback count, resampler resets, and dropped MIDI events.
- The channel filter and master output level are saved in plug-in state.

The virtual keyboard uses the same channel filter as external MIDI. In OMNI mode its generated note events use channel 1.

## 2. MIDI 1.0 message handling

All 16 MIDI channels have independent key and pedal state. The plug-in supports OMNI input by default and can optionally filter incoming channel-voice messages to one selected channel.

| Message | Behaviour in this instrument |
|---|---|
| Note On | Uses 7-bit velocity; velocities 1–127 activate a key. Overlapping same-pitch Note Ons are reference-counted per channel (up to 255 outstanding instances per key). |
| Note On velocity 0 | Treated as Note Off, as required by MIDI 1.0 practice. |
| Note Off | Releases one matching active Note On instance; repeated same-pitch Note Ons are reference-counted per channel. Sustain and sostenuto can keep released instances active. |
| Polyphonic Key Pressure (0xA0) | Parsed and retained per channel/key; the current trained model has no per-note pressure/timbre input. |
| Control Change (0xB0) | Supports the channel controls listed below. Other controllers are accepted as channel messages for telemetry but are not mapped to a model parameter. |
| Program Change (0xC0) | Parsed and retained per channel; it does not automatically change the model-year head or instrument selection. |
| Channel Pressure (0xD0) | Parsed and retained per channel; the trained model has no channel-pressure input. |
| Pitch Bend (0xE0) | Parsed as a 14-bit value (0–16383, centre 8192) and retained per channel; it is not yet applied to generated pitch. |

### Implemented Control Changes

- **CC0 / CC32 — Bank Select, 14-bit:** MSB and LSB are combined and retained per channel for the following Program Change. The current plug-in does not map banks to separate model banks automatically.
- **CC7 / CC39 — Channel Volume, 14-bit:** MSB and LSB are combined and retained per channel (default CC7 MSB=100). They are not applied to model velocity because the synthesizer has a single mixed output and no per-channel audio stems; scaling velocity would change the learned piano timbre instead of providing accurate channel gain.
- **CC11 / CC43 — Expression, 14-bit:** MSB and LSB are combined and retained per channel (default CC11 MSB=127). As with Channel Volume, these values are not yet rendered as independent per-channel gain.
- **CC64 — Sustain:** Threshold 64. Released keys remain active until pedal-up.
- **CC66 — Sostenuto:** Latches only keys that are physically down when the pedal transitions from off to on.
- **CC67 — Soft pedal:** Applies the model's current soft-pedal velocity factor to notes struck while active.
- **CC120 — All Sound Off:** Clears the channel's active key contribution. The model is recurrent and has a shared output tail, so this is not a guaranteed hard-zero of already-generated decay samples.
- **CC121 — Reset All Controllers:** Clears pedal/held/latch state and restores MIDI default controller values while preserving physically held keys.
- **CC123 — All Notes Off:** Releases currently down keys using normal note-off semantics; sustain and sostenuto can continue to hold the corresponding keys.
- **CC124–127 — Channel Mode messages:** Current active notes are released using note-off semantics. The single Piano-SSM instrument does not switch to multi-mode/omni/mono voice allocation.

For a key played on more than one MIDI channel, the model has one input lane for that pitch. The strongest active channel contribution is used; it does not create independent multi-timbral voices for the same pitch.

## 3. Timing, ordering and real-time path

- Host MIDI sample positions are translated from host-rate offsets to model-rate offsets.
- Physical MIDI events preserve the order supplied by JUCE for events at the same sample.
- Virtual-keyboard events are merged with physical MIDI events and sorted by model-sample offset plus a deterministic sequence number.
- Event storage is fixed-size; merging and sorting use preallocated arrays. The callback does not allocate memory or take a blocking lock for this work.
- The selected MIDI channel filter is atomic. Changing it requests an audio-thread MIDI-state reset so that keys held on a previously selected channel do not remain stuck.
- The existing event-capacity limit remains 4096 events per internal processing segment. Excess events increment the visible dropped-event counter instead of writing beyond the fixed buffer.

## 4. Explicit model limitations

The current MIDI layer follows the recommended default mapping for Channel Volume (CC7=100) and Expression (CC11=127), combining MSB/LSB pairs and retaining their 14-bit values. It deliberately does not multiply these values into note velocity: the model exposes one 88-key input and one shared audio output, so there is no accurate per-channel gain path without changing the learned velocity/timbre relationship. See the [MIDI 1.0 Control Change table](https://midi.org/midi-1-0-control-change-messages) and the [MIDI-CI Default Control Change Mapping Profile](https://amei.or.jp/midistandardcommittee/MIDI2.0/MIDI2.0-DOCS/M2-113-UM_1-0_Default_Control_Change_Mapping_Profile.pdf) for controller names, defaults and recommended response curves.

The current Piano-SSM model takes 88 key activations/velocities as its input. The MIDI snapshot intentionally supplies the note velocity without multiplying in CC7/CC11, preserving the learned velocity-to-timbre mapping. It does not expose separate synthesis controls for arbitrary controller data. The following MIDI data is parsed for compatibility/diagnostics but is **not yet rendered as an audio effect**:

- Pitch Bend / per-note pitch bend and MPE pitch dimensions
- Channel Pressure and Polyphonic Key Pressure as timbral modulation
- Program Change as an automatic model/year-head switch
- Modulation wheel, pan, brightness, RPN/NRPN, bank select and arbitrary CC mapping
- MIDI System Exclusive, MIDI System Common, MIDI real-time clock/start/stop and MIDI 2.0 UMP streams

The UI's recent-message display confirms that supported channel-voice messages reached the plug-in, not that every message has a corresponding audible control. Adding an audio effect requires a well-defined model parameter or a separately validated post-processing design; unsupported MIDI dimensions are not silently advertised as audible.

## 5. Validation added

The engine test suite now covers:

- All 88 piano key-note boundaries and velocity-zero note-off.
- Polyphony, overlapping same-pitch Note On/Off reference counting, sustain-held duplicate notes, and independent state across 16 channels.
- Sustain threshold, sustain release, re-strike and sostenuto capture behaviour.
- Soft pedal velocity scaling.
- 14-bit CC7/39 volume and CC11/43 expression, including the CC7=100/CC11=127 defaults and the deliberate separation from the model's trained velocity input.
- CC120, CC121, CC123 and CC124–127 channel-mode semantics.
- Pitch-bend value parsing, channel pressure, poly pressure and program-change parsing.
- MIDI reset behaviour.

The JUCE host integration test additionally exercises the actual processor's channel filter, OMNI mode, channel 16 input, note-off and CC123 processing without requiring an audio device.

Passing these tests validates message/state processing and timing in the tested paths. It does not prove compatibility with every controller, MPE implementation, System Exclusive device, MIDI 2.0 host, or every DAW/driver combination.

## 6. Build correction log

The first Windows build attempt for the redesigned UI/MIDI branch reached the C++ compile stage and exposed a malformed escape sequence in the JSON/diagnostic string literals added to `tests/host_test.cpp`. This was a test-source formatting issue; MSVC reported the invalid string literal suffixes and illegal escape sequences at the host-test report lines. The literals were corrected to standard C++ escaped quotes and newline sequences in commit `d904d69451401b0f9fbf1e09663d4eab89bb9009`.

The preceding build log also showed that the editor and MIDI source files were being compiled, with deprecation/conversion warnings but no reported fatal diagnostic in those translation units before the host-test compile failure stopped the build. The corrected revision still requires a fresh Windows CI run; do not infer a successful build from the earlier attempt.

