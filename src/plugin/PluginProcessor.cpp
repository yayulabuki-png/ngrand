#include "PluginProcessor.h"
#include "PluginEditor.h"

#include "cpu_features.h"
#include <juce_audio_basics/midi/juce_MidiFile.h>
#include <juce_audio_plugin_client/Standalone/juce_StandaloneFilterWindow.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <string>
#include <thread>
#include <limits>
#include <iterator>
#include <new>
#include <utility>

#if JUCE_WINDOWS
 #ifndef NOMINMAX
  #define NOMINMAX
 #endif
 #include <windows.h>
#endif

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter();

#ifndef PSSM_BUILD_VERSION
 #define PSSM_BUILD_VERSION "unknown"
#endif
#ifndef PSSM_BUILD_COMMIT
 #define PSSM_BUILD_COMMIT "unknown"
#endif

namespace {
constexpr int kMaxSourceRatio = 8;

float calibrateOutputGain(pssm::Synth& synth, const pssm::Model& model) {
    // Static calibration is done when a model is selected, never in processBlock().
    // Three C notes cover low, middle and upper registers without changing the model's
    // velocity response or applying any time-varying compression.
    const int totalSamples = juce::jmax(1, model.sampleRate / 5); // 200 ms per probe
    const int noteOff = totalSamples * 4 / 5;
    const int measureStart = juce::jmax(1, model.sampleRate / 50); // ignore first 20 ms
    const std::array<int, 3> probeNotes{{36, 60, 84}}; // C2, C4, C6
    std::vector<float> samples(static_cast<size_t>(totalSamples), 0.0f);

    double squareSum = 0.0;
    uint64_t measuredSamples = 0;
    float measuredPeak = 0.0f;

    for (const int note : probeNotes) {
        synth.reset();
        const pssm::MidiEvent events[] = {
            {0, 0x90, static_cast<uint8_t>(note), 100},
            {noteOff, 0x80, static_cast<uint8_t>(note), 0}
        };
        synth.process(samples.data(), totalSamples, events, 2);

        // Include the transient and release in the peak safety bound, while using
        // only the sustained portion for the target RMS calculation.
        for (int i = 0; i < totalSamples; ++i) {
            const float value = samples[static_cast<size_t>(i)];
            if (!std::isfinite(value))
                continue;
            measuredPeak = juce::jmax(measuredPeak, std::abs(value));
            if (i >= measureStart && i < noteOff) {
                squareSum += static_cast<double>(value) * value;
                ++measuredSamples;
            }
        }
    }

    synth.reset();
    if (measuredSamples == 0 || !std::isfinite(squareSum) || squareSum <= 1.0e-18)
        return 1.0f;

    const float measuredRms = static_cast<float>(
        std::sqrt(squareSum / static_cast<double>(measuredSamples)));
    if (!std::isfinite(measuredRms) || measuredRms <= 1.0e-6f)
        return 1.0f;

    constexpr float targetRms = 0.12589254f;   // -18 dBFS across the probe set
    constexpr float peakCeiling = 0.50118723f; // -6 dBFS single-note calibration ceiling
    constexpr float minimumGain = 0.25118864f; // -12 dB
    constexpr float maximumGain = 2.81838293f; // +9 dB

    const float rmsGain = targetRms / measuredRms;
    const float peakGain = measuredPeak > 1.0e-6f ? peakCeiling / measuredPeak : maximumGain;
    const float safeMaximum = juce::jmin(maximumGain, peakGain);
    const float safeMinimum = juce::jmin(minimumGain, safeMaximum);
    return juce::jlimit(safeMinimum, safeMaximum, rmsGain);
}

int calculateResamplerLatencySamples(int sourceRate, double hostRate) noexcept {
    if (sourceRate <= 0 || hostRate <= 0.0 || !std::isfinite(hostRate))
        return 0;
    const double speedRatio = static_cast<double>(sourceRate) / hostRate;
    if (!std::isfinite(speedRatio) || speedRatio <= 0.0 ||
        std::abs(speedRatio - 1.0) < 1.0e-12)
        return 0;
    return juce::jmax(0, static_cast<int>(std::lround(
        juce::WindowedSincInterpolator::getBaseLatency() / speedRatio)));
}

juce::File getCurrentPluginModuleFile() noexcept {
#if JUCE_WINDOWS
    HMODULE module = nullptr;
    const auto address = reinterpret_cast<LPCWSTR>(&createPluginFilter);
    constexpr DWORD flags = GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                            GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
    if (GetModuleHandleExW(flags, address, &module)) {
        std::array<wchar_t, 32768> path{};
        const DWORD length = GetModuleFileNameW(module, path.data(),
                                                static_cast<DWORD>(path.size()));
        if (length > 0 && length < path.size())
            return juce::File(juce::String(path.data()));
    }
#endif
    return juce::File::getSpecialLocation(juce::File::currentApplicationFile);
}

struct DiagnosticAudioGuard {
    DiagnosticAudioGuard(std::atomic<bool>& activeFlag, std::atomic<unsigned>& userCount) noexcept
        : active(activeFlag), users(userCount) {
        if (active.load(std::memory_order_acquire)) {
            users.fetch_add(1, std::memory_order_acquire);
            enabled = active.load(std::memory_order_acquire);
            if (!enabled)
                users.fetch_sub(1, std::memory_order_release);
        }
    }
    ~DiagnosticAudioGuard() {
        if (enabled)
            users.fetch_sub(1, std::memory_order_release);
    }
    std::atomic<bool>& active;
    std::atomic<unsigned>& users;
    bool enabled = false;
};

struct DiagnosticCue {
    uint32_t timeMs;
    uint8_t status;
    uint8_t note;
    uint8_t velocity;
};

void writeLittleEndian16(juce::FileOutputStream& stream, uint16_t value) {
    const uint8_t bytes[2] = {static_cast<uint8_t>(value & 0xffu),
                              static_cast<uint8_t>((value >> 8) & 0xffu)};
    stream.write(bytes, 2);
}

void writeLittleEndian32(juce::FileOutputStream& stream, uint32_t value) {
    const uint8_t bytes[4] = {static_cast<uint8_t>(value & 0xffu),
                              static_cast<uint8_t>((value >> 8) & 0xffu),
                              static_cast<uint8_t>((value >> 16) & 0xffu),
                              static_cast<uint8_t>((value >> 24) & 0xffu)};
    stream.write(bytes, 4);
}

bool writeFloatStereoWav(const juce::File& file, const float* samples,
                         size_t frames, int sampleRate) {
    if (samples == nullptr || frames == 0 || sampleRate <= 0)
        return false;
    const uint64_t dataBytes64 = static_cast<uint64_t>(frames) * 2u * sizeof(float);
    if (dataBytes64 > std::numeric_limits<uint32_t>::max() - 36u ||
        dataBytes64 > static_cast<uint64_t>(std::numeric_limits<int>::max()))
        return false;

    juce::FileOutputStream stream(file);
    if (!stream.openedOk())
        return false;
    stream.write("RIFF", 4);
    writeLittleEndian32(stream, 36u + static_cast<uint32_t>(dataBytes64));
    stream.write("WAVE", 4);
    stream.write("fmt ", 4);
    writeLittleEndian32(stream, 16u);
    writeLittleEndian16(stream, 3u); // IEEE float
    writeLittleEndian16(stream, 2u); // stereo
    writeLittleEndian32(stream, static_cast<uint32_t>(sampleRate));
    writeLittleEndian32(stream, static_cast<uint32_t>(sampleRate) * 2u * sizeof(float));
    writeLittleEndian16(stream, static_cast<uint16_t>(2u * sizeof(float)));
    writeLittleEndian16(stream, 32u);
    stream.write("data", 4);
    writeLittleEndian32(stream, static_cast<uint32_t>(dataBytes64));
    stream.write(samples, static_cast<int>(dataBytes64));
    stream.flush();
    return stream.getStatus().wasOk();
}

double samplesToDb(double value) {
    return value > 1.0e-15 ? 20.0 * std::log10(value) : -300.0;
}

struct RealtimeMeter {
    RealtimeMeter(std::atomic<float>& loadValue,
                  std::atomic<uint64_t>& lateCount,
                  double rate,
                  int blockSamples,
                  int channelCount,
                  PianoSSMProcessor::DiagnosticCallbackRecord* diagnosticRecords,
                  std::atomic<size_t>* diagnosticRecordCount,
                  size_t diagnosticRecordCapacity,
                  uint64_t& synthDurationNs,
                  uint64_t& resamplerDurationNs,
                  const std::atomic<uint64_t>& midiCounter,
                  uint64_t midiCountAtStart) noexcept
        : load(loadValue), late(lateCount), sampleRate(rate), samples(blockSamples),
          channels(channelCount), records(diagnosticRecords), recordCount(diagnosticRecordCount),
          recordCapacity(diagnosticRecordCapacity), synthNs(synthDurationNs),
          resamplerNs(resamplerDurationNs), midiEvents(midiCounter),
          midiEventsAtStart(midiCountAtStart), start(std::chrono::steady_clock::now()) {}

    ~RealtimeMeter() noexcept {
        if (samples <= 0 || sampleRate <= 0.0) {
            load.store(0.0f, std::memory_order_relaxed);
            return;
        }
        const auto elapsedNs = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - start).count());
        const double elapsed = static_cast<double>(elapsedNs) * 1.0e-9;
        const double budget = static_cast<double>(samples) / sampleRate;
        load.store(static_cast<float>(100.0 * elapsed / budget), std::memory_order_relaxed);
        // LATE is an elapsed callback-time over-budget counter, not an audio-driver XRUN counter.
        if (elapsed > budget)
            late.fetch_add(1, std::memory_order_relaxed);

        if (records != nullptr && recordCount != nullptr) {
            const size_t index = recordCount->fetch_add(1, std::memory_order_relaxed);
            if (index < recordCapacity) {
                auto& record = records[index];
                record.elapsedNs = elapsedNs;
                record.synthNs = synthNs;
                record.resamplerNs = resamplerNs;
                record.midiEvents = midiEvents.load(std::memory_order_relaxed) - midiEventsAtStart;
                record.blockSamples = static_cast<uint32_t>(samples);
                record.channels = static_cast<uint32_t>(channels);
            }
        }
    }

    std::atomic<float>& load;
    std::atomic<uint64_t>& late;
    double sampleRate;
    int samples;
    int channels;
    PianoSSMProcessor::DiagnosticCallbackRecord* records;
    std::atomic<size_t>* recordCount;
    size_t recordCapacity;
    uint64_t& synthNs;
    uint64_t& resamplerNs;
    const std::atomic<uint64_t>& midiEvents;
    uint64_t midiEventsAtStart;
    std::chrono::steady_clock::time_point start;
};
}

PianoSSMProcessor::PianoSSMProcessor()
    : AudioProcessor(BusesProperties().withOutput("Output", juce::AudioChannelSet::stereo(), true)) {
    for (auto& note : virtualNotes_) note.store(0, std::memory_order_relaxed);
    tryLoadDefaultBank();
}

const juce::String PianoSSMProcessor::getName() const {
    return JucePlugin_Name;
}

bool PianoSSMProcessor::startDiagnosticTest(juce::String& error) {
    if (getDiagnosticStatus() == DiagnosticStatus::running) {
        error = "A diagnostic capture is already running.";
        return false;
    }

    // Completion is published just before processBlock returns. Drain its final
    // audio-thread reader before changing the MIDI vector used by that callback.
    diagnosticCaptureActive_.store(false, std::memory_order_release);
    while (diagnosticAudioUsers_.load(std::memory_order_acquire) != 0)
        std::this_thread::yield();

    diagnosticMidiMode_.store(false, std::memory_order_release);
    diagnosticMidiEvents_.clear();
    diagnosticMidiSourceFile_ = juce::File{};
    diagnosticMidiFileDurationSeconds_ = 0.0;
    diagnosticMidiLoopDurationSeconds_ = 0.0;
    diagnosticMidiLoopDurationFrames_ = 0;
    diagnosticMidiPlaybackFrames_ = 0;
    diagnosticMidiNoteOnCount_ = 0;
    diagnosticMidiFileType_ = -1;
    diagnosticMidiPlaybackSeconds_ = 0;
    return startDiagnosticCapture(10, error);
}

bool PianoSSMProcessor::startMidiFileDiagnosticTest(const juce::File& midiFile,
                                                     juce::String& error,
                                                     int playbackSeconds) {
    if (getDiagnosticStatus() == DiagnosticStatus::running) {
        error = "A diagnostic capture is already running.";
        return false;
    }
    if (!isModelReady()) {
        error = "Load and apply a model before starting diagnostics.";
        return false;
    }
    if (playbackSeconds < 1 || playbackSeconds > 60) {
        error = "MIDI diagnostic playback duration must be between 1 and 60 seconds.";
        return false;
    }
    if (!midiFile.existsAsFile() ||
        (midiFile.getFileExtension().compareIgnoreCase(".mid") != 0 &&
         midiFile.getFileExtension().compareIgnoreCase(".midi") != 0)) {
        error = "Choose a valid Standard MIDI file (.mid or .midi).";
        return false;
    }
    constexpr int64_t kMaxMidiFileBytes = 64ll * 1024ll * 1024ll;
    if (midiFile.getSize() <= 0 || midiFile.getSize() > kMaxMidiFileBytes) {
        error = "The MIDI file is empty or exceeds the 64 MB diagnostic limit.";
        return false;
    }

    // Parse/merge tracks off the audio thread. JUCE applies the tempo map and handles
    // both ticks-per-quarter-note and SMPTE time formats before sample-frame mapping.
    juce::FileInputStream midiStream(midiFile);
    if (!midiStream.openedOk()) {
        error = "Cannot open the selected MIDI file.";
        return false;
    }
    juce::MidiFile midi;
    int midiFileType = -1;
    if (!midi.readFrom(midiStream, true, &midiFileType) ||
        midi.getNumTracks() <= 0 || midi.getTimeFormat() == 0) {
        error = "The selected file is not a readable Standard MIDI file.";
        return false;
    }
    midi.convertTimestampTicksToSeconds();

    const int rate = hostSampleRateDisplay_.load(std::memory_order_relaxed);
    if (rate < 8000 || rate > 192000) {
        error = "The active audio sample rate is not available.";
        return false;
    }

    struct ParsedEvent {
        double timeSeconds = 0.0;
        uint8_t status = 0, data1 = 0, data2 = 0;
    };
    std::vector<ParsedEvent> parsedEvents;
    uint64_t noteOnCount = 0;
    double latestEventSeconds = 0.0;
    try {
        for (int trackIndex = 0; trackIndex < midi.getNumTracks(); ++trackIndex) {
            const auto* track = midi.getTrack(trackIndex);
            if (track == nullptr)
                continue;
            for (int eventIndex = 0; eventIndex < track->getNumEvents(); ++eventIndex) {
                const auto* event = track->getEventPointer(eventIndex);
                if (event == nullptr)
                    continue;
                const auto& message = event->message;
                const auto* raw = message.getRawData();
                const int rawBytes = message.getRawDataSize();
                if (raw == nullptr || rawBytes < 2)
                    continue;

                const uint8_t status = raw[0];
                // Only MIDI 1.0 channel voice messages drive this piano model.
                // Meta, SysEx and system-common/realtime messages are not synth inputs.
                if (status < 0x80u || status >= 0xf0u)
                    continue;

                double timeSeconds = message.getTimeStamp();
                if (!std::isfinite(timeSeconds) || timeSeconds < -1.0e-9)
                    continue;
                timeSeconds = std::max(0.0, timeSeconds);
                const uint8_t data1 = static_cast<uint8_t>(raw[1] & 0x7fu);
                const uint8_t data2 = rawBytes > 2
                    ? static_cast<uint8_t>(raw[2] & 0x7fu) : uint8_t{0};

                if ((status & 0xf0u) == 0x90u && data2 != 0)
                    ++noteOnCount;
                latestEventSeconds = std::max(latestEventSeconds, timeSeconds);
                parsedEvents.push_back({timeSeconds, status, data1, data2});
                if (parsedEvents.size() > kDiagnosticMaxMidiEvents) {
                    error = "The MIDI file contains more than 250,000 channel events.";
                    return false;
                }
            }
        }
    } catch (const std::bad_alloc&) {
        error = "Not enough memory to parse the selected MIDI file.";
        return false;
    }

    if (parsedEvents.empty() || noteOnCount == 0) {
        error = "The MIDI file contains no playable Note-On events.";
        return false;
    }

    std::stable_sort(parsedEvents.begin(), parsedEvents.end(),
        [](const ParsedEvent& a, const ParsedEvent& b) {
            return a.timeSeconds < b.timeSeconds;
        });

    const double fileDurationSeconds = midi.getLastTimestamp();
    const double loopDurationSeconds = std::max(
        0.5, std::max(fileDurationSeconds, latestEventSeconds + 0.25));
    if (!std::isfinite(fileDurationSeconds) || !std::isfinite(loopDurationSeconds) ||
        loopDurationSeconds > 3600.0) {
        error = "The MIDI file has an invalid or excessively long timeline (maximum 60 minutes).";
        return false;
    }

    const uint64_t loopFrames = static_cast<uint64_t>(
        std::llround(loopDurationSeconds * static_cast<double>(rate)));
    if (loopFrames == 0) {
        error = "The MIDI file has no usable playback duration.";
        return false;
    }

    std::vector<DiagnosticMidiEvent> scheduledEvents;
    try {
        scheduledEvents.reserve(parsedEvents.size());
        for (const auto& event : parsedEvents) {
            const double framePosition = event.timeSeconds * static_cast<double>(rate);
            if (!std::isfinite(framePosition) || framePosition < 0.0 ||
                framePosition >= static_cast<double>(std::numeric_limits<uint64_t>::max())) {
                error = "The MIDI file contains an event outside the supported timeline.";
                return false;
            }
            scheduledEvents.push_back({
                static_cast<uint64_t>(std::llround(framePosition)),
                event.status, event.data1, event.data2
            });
        }
    } catch (const std::bad_alloc&) {
        error = "Not enough memory to prepare the MIDI event schedule.";
        return false;
    }

    // The previous diagnostic can have published "completed" while its final
    // processBlock is still unwinding. Wait on this UI/control thread before
    // replacing the event vector that the audio thread may just have read.
    diagnosticCaptureActive_.store(false, std::memory_order_release);
    while (diagnosticAudioUsers_.load(std::memory_order_acquire) != 0)
        std::this_thread::yield();

    diagnosticMidiEvents_ = std::move(scheduledEvents);
    diagnosticMidiSourceFile_ = midiFile;
    diagnosticMidiFileDurationSeconds_ = fileDurationSeconds;
    diagnosticMidiLoopDurationSeconds_ = loopDurationSeconds;
    diagnosticMidiLoopDurationFrames_ = loopFrames;
    diagnosticMidiPlaybackSeconds_ = playbackSeconds;
    diagnosticMidiPlaybackFrames_ = static_cast<uint64_t>(rate) *
                                     static_cast<uint64_t>(playbackSeconds);
    diagnosticMidiNoteOnCount_ = noteOnCount;
    diagnosticMidiFileType_ = midiFileType;
    diagnosticMidiMode_.store(true, std::memory_order_release);

    // Capture two seconds beyond MIDI playback so note releases and the final
    // all-channel sound-off transition can be measured.
    return startDiagnosticCapture(static_cast<size_t>(playbackSeconds) + 2u, error);
}

bool PianoSSMProcessor::startDiagnosticCapture(size_t durationSeconds, juce::String& error) {
    if (!isModelReady()) {
        error = "Load and apply a model before starting diagnostics.";
        return false;
    }
    const int rate = hostSampleRateDisplay_.load(std::memory_order_relaxed);
    if (rate < 8000 || rate > 192000 || durationSeconds == 0 ||
        durationSeconds > 62) {
        error = "The active audio sample rate or diagnostic duration is not available.";
        return false;
    }

    // Stop any previous capture and wait only on the message thread. The audio callback
    // never waits, allocates, locks, or performs file I/O.
    diagnosticCaptureActive_.store(false, std::memory_order_release);
    while (diagnosticAudioUsers_.load(std::memory_order_acquire) != 0)
        std::this_thread::yield();
    loopbackCapture_.stop();

    const size_t targetFrames = static_cast<size_t>(rate) * durationSeconds;
    try {
        diagnosticAudio_.assign(targetFrames * 2u, 0.0f);
        diagnosticRecords_.assign(kDiagnosticMaxCallbacks, DiagnosticCallbackRecord{});
    } catch (const std::bad_alloc&) {
        diagnosticAudio_.clear();
        diagnosticRecords_.clear();
        error = "Not enough memory to allocate the diagnostic capture.";
        diagnosticStatus_.store(DiagnosticStatus::failed, std::memory_order_release);
        return false;
    }

    diagnosticSampleRate_.store(rate, std::memory_order_relaxed);
    diagnosticTargetFrames_.store(targetFrames, std::memory_order_relaxed);
    diagnosticCapturedFrames_.store(0, std::memory_order_relaxed);
    diagnosticCallbackRecordCount_.store(0, std::memory_order_relaxed);
    diagnosticHostFramePosition_ = 0;
    diagnosticCueIndex_ = 0;
    diagnosticMidiEventIndex_ = 0;
    diagnosticMidiLoopIndex_ = 0;
    diagnosticMidiAllSoundsOffSent_ = false;
    diagnosticMidiScheduledEvents_.store(0, std::memory_order_relaxed);
    diagnosticMidiLoopsCompleted_.store(0, std::memory_order_relaxed);

    // Each run starts with clean, test-scoped counters.
    realtimeLoadPercent_.store(0.0f, std::memory_order_relaxed);
    realtimeLateCount_.store(0, std::memory_order_relaxed);
    resamplerResetCount_.store(0, std::memory_order_relaxed);
    droppedMidiEvents_.store(0, std::memory_order_relaxed);
    midiEventCount_.store(0, std::memory_order_relaxed);
    lastMidiEvent_.store(0, std::memory_order_relaxed);
    outputPeak_.store(0.0f, std::memory_order_relaxed);
    diagnosticStateResetDone_.store(false, std::memory_order_relaxed);
    diagnosticFirstCallbackQpc_.store(0, std::memory_order_relaxed);
    diagnosticQpcFrequency_.store(0, std::memory_order_relaxed);
    diagnosticResetPending_.store(true, std::memory_order_release);

    if (juce::StandalonePluginHolder::getInstance() != nullptr) {
        juce::String loopbackStartError;
        // WindowsLoopbackCapture adds two seconds to this duration, matching the
        // internal post-playback release tail (and caps its argument at 60 seconds).
        const size_t loopbackDuration = std::min<size_t>(durationSeconds, 60u);
        if (loopbackCapture_.start(static_cast<int>(loopbackDuration), loopbackStartError)) {
            loopbackCapture_.waitUntilStarted(1500);
        }
    }

    diagnosticStatus_.store(DiagnosticStatus::running, std::memory_order_release);
    diagnosticCaptureActive_.store(true, std::memory_order_release);
    error.clear();
    return true;
}

void PianoSSMProcessor::cancelDiagnosticTest() noexcept {
    const auto previous = diagnosticStatus_.load(std::memory_order_acquire);
    diagnosticCaptureActive_.store(false, std::memory_order_release);
    loopbackCapture_.stop();
    while (diagnosticAudioUsers_.load(std::memory_order_acquire) != 0)
        std::this_thread::yield();
    diagnosticResetPending_.store(false, std::memory_order_release);
    if (previous == DiagnosticStatus::running)
        diagnosticStatus_.store(DiagnosticStatus::cancelled, std::memory_order_release);
    requestMidiReset();
}

int PianoSSMProcessor::getDiagnosticProgressPercent() const noexcept {
    const size_t target = diagnosticTargetFrames_.load(std::memory_order_relaxed);
    if (target == 0)
        return 0;
    const size_t captured = diagnosticCapturedFrames_.load(std::memory_order_relaxed);
    return juce::jlimit(0, 100, static_cast<int>(100u * juce::jmin(captured, target) / target));
}

bool PianoSSMProcessor::saveDiagnosticPackage(const juce::File& runDirectory, juce::String& error) {
    if (getDiagnosticStatus() != DiagnosticStatus::completed) {
        error = "The diagnostic capture has not completed.";
        return false;
    }

    diagnosticCaptureActive_.store(false, std::memory_order_release);
    loopbackCapture_.stop();
    while (diagnosticAudioUsers_.load(std::memory_order_acquire) != 0)
        std::this_thread::yield();

    const size_t frames = diagnosticCapturedFrames_.load(std::memory_order_acquire);
    const int sampleRate = diagnosticSampleRate_.load(std::memory_order_relaxed);
    const bool midiMode = diagnosticMidiMode_.load(std::memory_order_acquire);
    if (!diagnosticStateResetDone_.load(std::memory_order_acquire)) {
        error = "The diagnostic audio engine was not reset before capture.";
        return false;
    }
    if (frames == 0 || sampleRate <= 0 || diagnosticAudio_.size() < frames * 2u) {
        error = "The diagnostic capture is empty or incomplete.";
        return false;
    }
    if (runDirectory.createDirectory().failed()) {
        error = "Cannot create diagnostic output folder: " + runDirectory.getFullPathName();
        return false;
    }

    const auto wavFile = runDirectory.getChildFile("audio_capture_float32_stereo.wav");
    if (!writeFloatStereoWav(wavFile, diagnosticAudio_.data(), frames, sampleRate)) {
        error = "Failed to write the diagnostic WAV file.";
        return false;
    }

    juce::File midiSourceCopy;
    juce::File midiScheduleFile;
    bool midiSourceCopied = false;
    bool midiScheduleSaved = false;
    if (midiMode) {
        midiSourceCopy = runDirectory.getChildFile("input_midi_original.mid");
        midiSourceCopied = diagnosticMidiSourceFile_.copyFileTo(midiSourceCopy);
        if (!midiSourceCopied) {
            error = "Could not copy the selected MIDI file into the diagnostic package.";
            return false;
        }

        midiScheduleFile = runDirectory.getChildFile("midi_event_schedule.csv");
        juce::String midiCsv(
            "event_index,loop_relative_seconds,loop_relative_host_frame,status_hex,channel,data1,data2\n");
        for (size_t i = 0; i < diagnosticMidiEvents_.size(); ++i) {
            const auto& event = diagnosticMidiEvents_[i];
            const int channel = (event.status & 0x0fu) + 1;
            midiCsv += juce::String(static_cast<int64_t>(i)) + "," +
                juce::String(static_cast<double>(event.sampleFrame) / sampleRate, 9) + "," +
                juce::String(static_cast<int64_t>(event.sampleFrame)) + "," +
                juce::String::toHexString(static_cast<int>(event.status)).paddedLeft('0', 2) + "," +
                juce::String(channel) + "," + juce::String(static_cast<int>(event.data1)) + "," +
                juce::String(static_cast<int>(event.data2)) + "\n";
        }
        midiScheduleSaved = midiScheduleFile.replaceWithText(midiCsv);
        if (!midiScheduleSaved) {
            error = "Could not write midi_event_schedule.csv.";
            return false;
        }
    }

    const auto loopbackSnapshot = loopbackCapture_.getSnapshot();
    const uint64_t internalFirstCallbackQpc =
        diagnosticFirstCallbackQpc_.load(std::memory_order_relaxed);
    const uint64_t internalQpcFrequency =
        diagnosticQpcFrequency_.load(std::memory_order_relaxed);
    bool loopbackPacketOffsetAvailable = false;
    double loopbackFirstPacketOffsetMs = 0.0;
    if (internalFirstCallbackQpc != 0 && internalQpcFrequency != 0 &&
        loopbackSnapshot.firstPacketQpc100ns != 0) {
        const double internalTime100ns =
            static_cast<double>(internalFirstCallbackQpc) * 1.0e7 /
            static_cast<double>(internalQpcFrequency);
        loopbackFirstPacketOffsetMs =
            (static_cast<double>(loopbackSnapshot.firstPacketQpc100ns) -
             internalTime100ns) / 1.0e4;
        loopbackPacketOffsetAvailable = std::isfinite(loopbackFirstPacketOffsetMs);
    }
    std::vector<float> loopbackSamples;
    int loopbackSampleRate = 0;
    juce::String loopbackCopyError;
    const bool loopbackCopied = loopbackSnapshot.attempted &&
        loopbackCapture_.copyCapturedStereo(loopbackSamples, loopbackSampleRate, loopbackCopyError);
    juce::File loopbackWavFile;
    bool loopbackWavSaved = false;
    if (loopbackCopied) {
        loopbackWavFile = runDirectory.getChildFile("audio_wasapi_loopback_float32_stereo.wav");
        loopbackWavSaved = writeFloatStereoWav(loopbackWavFile, loopbackSamples.data(),
                                                loopbackSamples.size() / 2u, loopbackSampleRate);
        if (!loopbackWavSaved)
            loopbackCopyError = "WASAPI capture succeeded, but writing its WAV file failed.";
    } else if (loopbackSnapshot.attempted && loopbackCopyError.isEmpty()) {
        loopbackCopyError = loopbackSnapshot.error;
    }

    const size_t recordCount = juce::jmin(diagnosticCallbackRecordCount_.load(std::memory_order_acquire),
                                          diagnosticRecords_.size());
    juce::String csv("callback_index,block_samples,channels,callback_us,budget_us,load_percent,late,synth_us,resampler_us,midi_events\n");
    std::vector<uint64_t> callbackDurations;
    callbackDurations.reserve(recordCount);
    double callbackTotalUs = 0.0;
    double maxLoadPercent = 0.0;
    double synthTotalUs = 0.0, synthMaxUs = 0.0;
    double resamplerTotalUs = 0.0, resamplerMaxUs = 0.0;
    uint64_t callbackLateCount = 0;
    uint64_t midiEventsInRecords = 0;
    int minBlock = std::numeric_limits<int>::max();
    int maxBlock = 0;
    int recordedChannels = 2;

    for (size_t i = 0; i < recordCount; ++i) {
        const auto& record = diagnosticRecords_[i];
        const double callbackUs = static_cast<double>(record.elapsedNs) / 1000.0;
        const double synthUs = static_cast<double>(record.synthNs) / 1000.0;
        const double resamplerUs = static_cast<double>(record.resamplerNs) / 1000.0;
        const double budgetUs = record.blockSamples > 0
            ? 1.0e6 * static_cast<double>(record.blockSamples) / sampleRate : 0.0;
        const double load = budgetUs > 0.0 ? 100.0 * callbackUs / budgetUs : 0.0;
        const bool late = budgetUs > 0.0 && callbackUs > budgetUs;
        if (late) ++callbackLateCount;
        callbackTotalUs += callbackUs;
        maxLoadPercent = juce::jmax(maxLoadPercent, load);
        synthTotalUs += synthUs;
        synthMaxUs = juce::jmax(synthMaxUs, synthUs);
        resamplerTotalUs += resamplerUs;
        resamplerMaxUs = juce::jmax(resamplerMaxUs, resamplerUs);
        midiEventsInRecords += record.midiEvents;
        if (record.blockSamples > 0) {
            minBlock = juce::jmin(minBlock, static_cast<int>(record.blockSamples));
            maxBlock = juce::jmax(maxBlock, static_cast<int>(record.blockSamples));
        }
        recordedChannels = static_cast<int>(record.channels);
        callbackDurations.push_back(record.elapsedNs);
        csv += juce::String(static_cast<int64_t>(i)) + "," +
               juce::String(static_cast<int>(record.blockSamples)) + "," +
               juce::String(static_cast<int>(record.channels)) + "," +
               juce::String(callbackUs, 3) + "," + juce::String(budgetUs, 3) + "," +
               juce::String(load, 2) + "," + (late ? "1" : "0") + "," +
               juce::String(synthUs, 3) + "," + juce::String(resamplerUs, 3) + "," +
               juce::String(static_cast<int64_t>(record.midiEvents)) + "\n";
    }
    auto csvFile = runDirectory.getChildFile("callback_metrics.csv");
    if (!csvFile.replaceWithText(csv)) {
        error = "Failed to write callback_metrics.csv.";
        return false;
    }

    std::sort(callbackDurations.begin(), callbackDurations.end());
    const auto percentileUs = [&callbackDurations](double percentile) {
        if (callbackDurations.empty()) return 0.0;
        const size_t index = juce::jmin(callbackDurations.size() - 1,
            static_cast<size_t>(percentile * static_cast<double>(callbackDurations.size() - 1)));
        return static_cast<double>(callbackDurations[index]) / 1000.0;
    };
    const double meanCallbackUs = recordCount > 0 ? callbackTotalUs / recordCount : 0.0;

    double leftSq = 0.0, rightSq = 0.0, idleLeftSq = 0.0, idleRightSq = 0.0;
    double leftMean = 0.0, rightMean = 0.0;
    double idleLeftPeak = 0.0, idleRightPeak = 0.0, totalPeak = 0.0;
    uint64_t nonFiniteSamples = 0, clippedSamples = 0;
    // A MIDI-file run may begin with music immediately. Only the interval before
    // its first event is an idle measurement; do not label active music as idle.
    const size_t idleFrames = midiMode
        ? juce::jmin(frames, diagnosticMidiEvents_.empty()
              ? size_t{0} : static_cast<size_t>(diagnosticMidiEvents_.front().sampleFrame))
        : juce::jmin(frames, static_cast<size_t>(sampleRate) * 2u);
    for (size_t i = 0; i < frames; ++i) {
        const double left = diagnosticAudio_[i * 2u];
        const double right = diagnosticAudio_[i * 2u + 1u];
        if (!std::isfinite(left) || !std::isfinite(right)) {
            ++nonFiniteSamples;
            continue;
        }
        leftSq += left * left;
        rightSq += right * right;
        leftMean += left;
        rightMean += right;
        totalPeak = juce::jmax(totalPeak, juce::jmax(std::abs(left), std::abs(right)));
        if (std::abs(left) >= 1.0 || std::abs(right) >= 1.0)
            ++clippedSamples;
        if (i < idleFrames) {
            idleLeftSq += left * left;
            idleRightSq += right * right;
            idleLeftPeak = juce::jmax(idleLeftPeak, std::abs(left));
            idleRightPeak = juce::jmax(idleRightPeak, std::abs(right));
        }
    }
    const double safeFrameCount = static_cast<double>(juce::jmax<size_t>(1, frames));
    const double safeIdleCount = static_cast<double>(juce::jmax<size_t>(1, idleFrames));
    const double leftRms = std::sqrt(leftSq / safeFrameCount);
    const double rightRms = std::sqrt(rightSq / safeFrameCount);
    const double idleLeftRms = std::sqrt(idleLeftSq / safeIdleCount);
    const double idleRightRms = std::sqrt(idleRightSq / safeIdleCount);
    const double dcLeft = leftMean / safeFrameCount;
    const double dcRight = rightMean / safeFrameCount;

    const juce::File bankFile(getBankPath());
    const bool bankExists = bankFile.existsAsFile();

    juce::String audioDeviceName = "Unavailable";
    juce::String audioDeviceType = "Unavailable";
    juce::String audioDeviceOutputChannels;
    juce::String audioDeviceSetupXml;
    double audioDeviceSampleRate = 0.0;
    int audioDeviceBufferSize = 0;
    if (juce::StandalonePluginHolder::getInstance() != nullptr) {
        if (auto* holder = juce::StandalonePluginHolder::getInstance()) {
            audioDeviceType = holder->deviceManager.getCurrentAudioDeviceType();
            if (auto* device = holder->deviceManager.getCurrentAudioDevice()) {
                audioDeviceName = device->getName();
                audioDeviceSampleRate = device->getCurrentSampleRate();
                audioDeviceBufferSize = device->getCurrentBufferSizeSamples();
                const auto channelNames = device->getOutputChannelNames();
                const auto activeChannels = device->getActiveOutputChannels();
                juce::StringArray activeNames;
                for (int i = 0; i < channelNames.size(); ++i)
                    if (activeChannels[i])
                        activeNames.add(channelNames[i]);
                audioDeviceOutputChannels = activeNames.joinIntoString(", ");
            }
            if (auto setup = holder->deviceManager.createStateXml())
                audioDeviceSetupXml = setup->toString();
        }
    }

    juce::File audioSetupFile;
    if (audioDeviceSetupXml.isNotEmpty()) {
        audioSetupFile = runDirectory.getChildFile("audio_device_setup.xml");
        if (!audioSetupFile.replaceWithText(audioDeviceSetupXml)) {
            error = "Failed to write audio_device_setup.xml.";
            return false;
        }
    }

    auto* report = new juce::DynamicObject();
    report->setProperty("schema_version", 1);
    report->setProperty("created_local", juce::Time::getCurrentTime().toISO8601(true));
    report->setProperty("application", "Piano-SSM Standalone diagnostic capture");
    report->setProperty("application_version", PSSM_BUILD_VERSION);
    report->setProperty("build_commit", PSSM_BUILD_COMMIT);
    report->setProperty("juce_version", juce::SystemStats::getJUCEVersion());
    report->setProperty("os", juce::SystemStats::getOperatingSystemName());
    report->setProperty("device_description", juce::SystemStats::getDeviceDescription());
    report->setProperty("cpu_vendor", juce::SystemStats::getCpuVendor());
    report->setProperty("logical_cpu_count", juce::SystemStats::getNumCpus());
    report->setProperty("cpu_speed_mhz", juce::SystemStats::getCpuSpeedInMegaherz());
    report->setProperty("ram_mb", juce::SystemStats::getMemorySizeInMegabytes());
    report->setProperty("simd_kernel", pssm::cpuFeatures().usable() ? "AVX2_FMA3" : "SCALAR");
    report->setProperty("audio_device_name", audioDeviceName);
    report->setProperty("audio_backend_type", audioDeviceType);
    report->setProperty("audio_device_sample_rate_hz", audioDeviceSampleRate);
    report->setProperty("audio_device_buffer_size_samples", audioDeviceBufferSize);
    report->setProperty("audio_device_active_output_channels", audioDeviceOutputChannels);
    report->setProperty("audio_device_setup_file",
        audioSetupFile.existsAsFile() ? audioSetupFile.getFileName() : juce::String());
    report->setProperty("host_sample_rate_hz", sampleRate);
    report->setProperty("recorded_channels", recordedChannels);
    report->setProperty("diagnostic_state_reset_applied",
                        diagnosticStateResetDone_.load(std::memory_order_relaxed));
    report->setProperty("recorded_frames", static_cast<int64_t>(frames));
    report->setProperty("recorded_duration_seconds", static_cast<double>(frames) / sampleRate);
    report->setProperty("diagnostic_mode", midiMode ? "midi_file_playback" : "built_in_probe_sequence");
    report->setProperty("midi_source_file_name",
                        midiMode ? diagnosticMidiSourceFile_.getFileName() : juce::String());
    report->setProperty("midi_source_copy_file",
                        midiSourceCopied ? midiSourceCopy.getFileName() : juce::String());
    report->setProperty("midi_schedule_csv_file",
                        midiScheduleSaved ? midiScheduleFile.getFileName() : juce::String());
    report->setProperty("midi_file_type", midiMode ? diagnosticMidiFileType_ : -1);
    report->setProperty("midi_file_duration_seconds",
                        midiMode ? diagnosticMidiFileDurationSeconds_ : 0.0);
    report->setProperty("midi_loop_duration_seconds",
                        midiMode ? diagnosticMidiLoopDurationSeconds_ : 0.0);
    report->setProperty("midi_playback_duration_seconds",
                        midiMode ? diagnosticMidiPlaybackSeconds_ : 0);
    report->setProperty("midi_capture_duration_seconds",
                        midiMode ? static_cast<double>(frames) / sampleRate : 0.0);
    report->setProperty("midi_file_channel_event_count",
                        midiMode ? static_cast<int64_t>(diagnosticMidiEvents_.size()) : 0);
    report->setProperty("midi_file_note_on_count",
                        midiMode ? static_cast<int64_t>(diagnosticMidiNoteOnCount_) : 0);
    report->setProperty("midi_loops_completed",
                        midiMode ? static_cast<int64_t>(
                            diagnosticMidiLoopsCompleted_.load(std::memory_order_relaxed)) : 0);
    report->setProperty("midi_events_scheduled",
                        midiMode ? static_cast<int64_t>(
                            diagnosticMidiScheduledEvents_.load(std::memory_order_relaxed)) : 0);
    report->setProperty("idle_measurement_basis",
                        midiMode ? "pre_first_midi_event" : "first_two_seconds_after_reset");
    report->setProperty("idle_measurement_duration_seconds",
                        static_cast<double>(idleFrames) / sampleRate);
    report->setProperty("model_size", pssm::modelSizeName(getSelectedSize()));
    report->setProperty("model_sample_rate_hz", getSelectedSampleRate());
    report->setProperty("model_year_head", static_cast<int>(getSelectedYear()));
    report->setProperty("midi_channel_filter", getMidiChannelFilter());
    report->setProperty("host_latency_samples", getLatencySamples());
    report->setProperty("master_gain_linear", masterGain_.load(std::memory_order_relaxed));
    report->setProperty("master_gain_db",
        juce::Decibels::gainToDecibels(masterGain_.load(std::memory_order_relaxed), -90.0f));
    report->setProperty("automatic_model_gain_linear", autoGainLinear_.load(std::memory_order_relaxed));
    report->setProperty("automatic_model_gain_db",
        juce::Decibels::gainToDecibels(autoGainLinear_.load(std::memory_order_relaxed), -90.0f));
    report->setProperty("model_bank_file_name", bankExists ? bankFile.getFileName() : juce::String());
    report->setProperty("model_bank_bytes", bankExists ? static_cast<int64_t>(bankFile.getSize()) : 0);
    report->setProperty("midi_events", static_cast<int64_t>(midiEventCount_.load(std::memory_order_relaxed)));
    report->setProperty("midi_events_in_callback_log", static_cast<int64_t>(midiEventsInRecords));
    report->setProperty("dropped_midi_events", static_cast<int64_t>(droppedMidiEvents_.load(std::memory_order_relaxed)));
    report->setProperty("resampler_resets", static_cast<int64_t>(resamplerResetCount_.load(std::memory_order_relaxed)));
    report->setProperty("callback_count", static_cast<int64_t>(recordCount));
    report->setProperty("callback_records_capacity", static_cast<int64_t>(diagnosticRecords_.size()));
    report->setProperty("callback_records_truncated", diagnosticCallbackRecordCount_.load(std::memory_order_relaxed) > diagnosticRecords_.size());
    report->setProperty("callback_mean_us", meanCallbackUs);
    report->setProperty("callback_p95_us", percentileUs(0.95));
    report->setProperty("callback_max_us", percentileUs(1.0));
    report->setProperty("callback_max_load_percent", maxLoadPercent);
    report->setProperty("callback_over_budget_count", static_cast<int64_t>(callbackLateCount));
    report->setProperty("late_counter_total", static_cast<int64_t>(realtimeLateCount_.load(std::memory_order_relaxed)));
    report->setProperty("minimum_block_samples", minBlock == std::numeric_limits<int>::max() ? 0 : minBlock);
    report->setProperty("maximum_block_samples", maxBlock);
    report->setProperty("synth_total_us", synthTotalUs);
    report->setProperty("synth_max_per_callback_us", synthMaxUs);
    report->setProperty("resampler_total_us", resamplerTotalUs);
    report->setProperty("resampler_max_per_callback_us", resamplerMaxUs);
    report->setProperty("audio_peak_dbfs", samplesToDb(totalPeak));
    report->setProperty("audio_left_rms_dbfs", samplesToDb(leftRms));
    report->setProperty("audio_right_rms_dbfs", samplesToDb(rightRms));
    report->setProperty("idle_first_2s_left_rms_dbfs", samplesToDb(idleLeftRms));
    report->setProperty("idle_first_2s_right_rms_dbfs", samplesToDb(idleRightRms));
    report->setProperty("idle_first_2s_left_peak_dbfs", samplesToDb(idleLeftPeak));
    report->setProperty("idle_first_2s_right_peak_dbfs", samplesToDb(idleRightPeak));
    report->setProperty("audio_left_dc_offset", dcLeft);
    report->setProperty("audio_right_dc_offset", dcRight);
    report->setProperty("non_finite_frames", static_cast<int64_t>(nonFiniteSamples));
    report->setProperty("frames_with_full_scale_samples", static_cast<int64_t>(clippedSamples));
    report->setProperty("wav_format", "WAVE_FORMAT_IEEE_FLOAT, 32-bit, stereo, interleaved");
    report->setProperty("wav_file", wavFile.getFileName());
    report->setProperty("callback_metrics_file", csvFile.getFileName());
    report->setProperty("wasapi_loopback_attempted", loopbackSnapshot.attempted);
    report->setProperty("wasapi_loopback_started", loopbackSnapshot.started);
    report->setProperty("wasapi_loopback_finished", loopbackSnapshot.finished);
    report->setProperty("wasapi_loopback_wav_saved", loopbackWavSaved);
    report->setProperty("wasapi_loopback_sample_rate_hz", loopbackSampleRate);
    report->setProperty("wasapi_loopback_source_channels", loopbackSnapshot.sourceChannels);
    report->setProperty("wasapi_loopback_captured_frames",
                        static_cast<int64_t>(loopbackSnapshot.capturedFrames));
    report->setProperty("wasapi_loopback_duration_seconds",
        loopbackSampleRate > 0
            ? static_cast<double>(loopbackSnapshot.capturedFrames) / loopbackSampleRate : 0.0);
    report->setProperty("wasapi_loopback_endpoint_id", loopbackSnapshot.endpointId);
    report->setProperty("wasapi_loopback_first_packet_discontinuity",
                        loopbackSnapshot.firstPacketDiscontinuity);
    report->setProperty("wasapi_loopback_discontinuities",
                        static_cast<int64_t>(loopbackSnapshot.discontinuities));
    report->setProperty("wasapi_loopback_timestamp_errors",
                        static_cast<int64_t>(loopbackSnapshot.timestampErrors));
    report->setProperty("internal_first_callback_qpc",
                        static_cast<int64_t>(internalFirstCallbackQpc));
    report->setProperty("internal_qpc_frequency_hz",
                        static_cast<int64_t>(internalQpcFrequency));
    report->setProperty("wasapi_loopback_start_qpc",
                        static_cast<int64_t>(loopbackSnapshot.startQpc));
    report->setProperty("wasapi_loopback_qpc_frequency_hz",
                        static_cast<int64_t>(loopbackSnapshot.qpcFrequency));
    report->setProperty("wasapi_loopback_first_packet_qpc_100ns",
                        static_cast<int64_t>(loopbackSnapshot.firstPacketQpc100ns));
    report->setProperty("wasapi_first_packet_offset_available",
                        loopbackPacketOffsetAvailable);
    report->setProperty("wasapi_first_packet_offset_from_internal_ms",
                        loopbackPacketOffsetAvailable ? loopbackFirstPacketOffsetMs : 0.0);
    report->setProperty("wasapi_first_discontinuity_available",
                        loopbackSnapshot.firstDiscontinuityAvailable);
    report->setProperty("wasapi_first_discontinuity_frame",
                        static_cast<int64_t>(loopbackSnapshot.firstDiscontinuityFrame));
    report->setProperty("wasapi_first_discontinuity_qpc_100ns",
                        static_cast<int64_t>(loopbackSnapshot.firstDiscontinuityQpc100ns));
    report->setProperty("wasapi_first_discontinuity_time_seconds",
        loopbackSnapshot.sampleRate > 0 && loopbackSnapshot.firstDiscontinuityAvailable
            ? static_cast<double>(loopbackSnapshot.firstDiscontinuityFrame) /
              static_cast<double>(loopbackSnapshot.sampleRate) : 0.0);
    report->setProperty("wasapi_loopback_error",
                        loopbackCopyError.isNotEmpty() ? loopbackCopyError : loopbackSnapshot.error);
    report->setProperty("wasapi_loopback_wav_file",
                        loopbackWavSaved ? loopbackWavFile.getFileName() : juce::String());

    const auto jsonFile = runDirectory.getChildFile("diagnostic_report.json");
    if (!jsonFile.replaceWithText(juce::JSON::toString(juce::var(report), true))) {
        error = "Failed to write diagnostic_report.json.";
        return false;
    }

    juce::String readme =
        "PIANO-SSM STANDALONE DIAGNOSTIC PACKAGE\n"
        "=======================================\n\n"
        "This folder contains the audio produced by the plugin's actual Standalone audio callback.\n"
        "The WAV is the digital output after the plugin's model resampling and master gain, before\n"
        "the Windows audio driver / DAC. It does not record the analogue output of the speakers.\n\n";
    if (midiMode) {
        readme += "TEST SEQUENCE (MIDI file)\n"
                  "0 - " + juce::String(diagnosticMidiPlaybackSeconds_) +
                  " s: selected MIDI file rendered with its tempo map and channel-voice tracks.\n"
                  "Short files loop until the playback limit; longer files stop at that limit.\n"
                  "All channels are released at the end; the following 2 seconds capture the release tail.\n"
                  "The original MIDI and its merged event schedule are included.\n\n";
    } else {
        readme += "TEST SEQUENCE (10 seconds total)\n"
                  "0.0 - 2.0 s: clean zero-MIDI baseline after a full SSM + resampler reset\n"
                  "2.0 - 5.7 s: C2, C4 and C6 single-note probes\n"
                  "5.9 - 7.2 s: C3-E3-G3 chord\n"
                  "7.6 - 8.55 s: short C4-E4-G4 notes\n"
                  "8.55 - 10.0 s: release tail / idle\n\n";
    }
    readme += "FILES\n"
        "- audio_capture_float32_stereo.wav: 32-bit float stereo WAV at the active host sample rate\n"
        "- diagnostic_report.json: operating system, CPU, model, gain, timing and audio statistics\n"
        "- callback_metrics.csv: one row per real audio callback, including block time and DSP stage time\n"
        "- audio_device_setup.xml: JUCE Standalone audio backend/device setup snapshot, when available\n"
        "- audio_wasapi_loopback_float32_stereo.wav: Windows shared render-endpoint loopback, when supported\n";
    if (midiMode)
        readme += "- input_midi_original.mid: exact copy of the selected source file\n"
                  "- midi_event_schedule.csv: merged channel-voice events with loop-relative timing\n";
    readme +=
        "- diagnostic_report.json includes the default WASAPI endpoint ID and separately reports a discontinuity flag on the first packet versus gaps inside the captured stream.\n\n"
        "WASAPI LOOPBACK NOTES\n"
        "The capture waits briefly for WASAPI to start before enabling the internal WAV capture.\n"
        "A discontinuity flag on the first packet is reported separately: capture may begin midway through the already-running render stream. The discontinuity counter therefore counts only later gaps inside the recorded interval.\n"
        "The reported first-packet QPC offset is an approximate packet-clock timestamp, not waveform alignment or analogue playback/round-trip latency.\n"
        "The loopback WAV is the Windows shared-mode digital render mix before the DAC. It may include audio\n"
        "from other applications. Exclusive-mode-only devices or unavailable render endpoints may not\n"
        "support this capture; diagnostic_report.json records the reason. This is not an analogue recording\n"
        "of speakers, amplifier, or cabling.\n\n"
        "The report includes active audio device/backend name, device sample rate, device buffer size and active output names.\n"
        "Please zip this run folder and review audio_device_setup.xml before sharing if it contains MIDI device names.\n";
    const auto readmeFile = runDirectory.getChildFile("README_KO_EN.txt");
    if (!readmeFile.replaceWithText(readme)) {
        error = "Failed to write the diagnostic README.";
        return false;
    }

    error.clear();
    return true;
}

void PianoSSMProcessor::prepareToPlay(double sampleRate, int samplesPerBlockExpected) {
    hostSampleRate_ = sampleRate > 1.0 ? sampleRate : 44100.0;
    hostSampleRateDisplay_.store(static_cast<int>(std::lround(hostSampleRate_)), std::memory_order_relaxed);
    maxBlockSize_ = juce::jlimit(64, kMaxHostBlock, juce::jmax(64, samplesPerBlockExpected));
    sourceScratch_.resize(static_cast<size_t>(maxBlockSize_) * kMaxSourceRatio + 64);
    gainSmoothingCoeff_ = 1.0f - std::exp(-1.0f / (0.010f * static_cast<float>(hostSampleRate_)));
    const int active = activeSlot_.load(std::memory_order_acquire);
    const float calibration = active >= 0
        ? slots_[static_cast<size_t>(active)].outputCalibrationGain : 1.0f;
    currentGain_ = masterGain_.load(std::memory_order_relaxed) * calibration;

    if (active >= 0) {
        slots_[static_cast<size_t>(active)].resampler.reset();
        slots_[static_cast<size_t>(active)].resamplePosition = 1.0;
    }
    const int sourceRate = active >= 0
        ? slots_[static_cast<size_t>(active)].model.sampleRate : 0;
    setLatencySamples(calculateResamplerLatencySamples(sourceRate, hostSampleRate_));
}

void PianoSSMProcessor::releaseResources() {
    // Runtime model memory is retained so restarting the audio device does not reload weights.
}

bool PianoSSMProcessor::isBusesLayoutSupported(const BusesLayout& layouts) const {
    const auto output = layouts.getMainOutputChannelSet();
    return output == juce::AudioChannelSet::mono() || output == juce::AudioChannelSet::stereo();
}

void PianoSSMProcessor::setMasterGain(float linearGain) noexcept {
    // Keep the user fader at or below unity. Per-model automatic calibration already
    // raises quiet models; allowing another +6 dB caused the supplied diagnostic to exceed
    // 0 dBFS on a three-note chord and clip in the Windows output path.
    masterGain_.store(juce::jlimit(0.0f, 1.0f, linearGain), std::memory_order_relaxed);
}

int PianoSSMProcessor::acquireActiveSlot() noexcept {
    for (;;) {
        const int index = activeSlot_.load(std::memory_order_acquire);
        if (index < 0) return -1;
        auto& slot = slots_[static_cast<size_t>(index)];
        slot.readers.fetch_add(1, std::memory_order_acquire);
        if (activeSlot_.load(std::memory_order_acquire) == index) return index;
        slot.readers.fetch_sub(1, std::memory_order_release);
    }
}

void PianoSSMProcessor::releaseActiveSlot(int index) noexcept {
    if (index >= 0)
        slots_[static_cast<size_t>(index)].readers.fetch_sub(1, std::memory_order_release);
}

void PianoSSMProcessor::processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midiMessages) {
    juce::ScopedNoDenormals noDenormals;
    DiagnosticAudioGuard diagnosticGuard(diagnosticCaptureActive_, diagnosticAudioUsers_);
#if JUCE_WINDOWS
    if (diagnosticGuard.enabled &&
        diagnosticFirstCallbackQpc_.load(std::memory_order_relaxed) == 0) {
        LARGE_INTEGER counter{};
        LARGE_INTEGER frequency{};
        if (QueryPerformanceCounter(&counter) != 0 &&
            QueryPerformanceFrequency(&frequency) != 0) {
            uint64_t expected = 0;
            diagnosticFirstCallbackQpc_.compare_exchange_strong(
                expected, static_cast<uint64_t>(counter.QuadPart),
                std::memory_order_relaxed);
            diagnosticQpcFrequency_.store(
                static_cast<uint64_t>(frequency.QuadPart), std::memory_order_relaxed);
        }
    }
#endif
    const int totalSamples = buffer.getNumSamples();
    const int channels = buffer.getNumChannels();
    uint64_t diagnosticSynthNs = 0;
    uint64_t diagnosticResamplerNs = 0;
    const uint64_t midiCountAtStart = midiEventCount_.load(std::memory_order_relaxed);
    auto* diagnosticRecords = diagnosticGuard.enabled ? diagnosticRecords_.data() : nullptr;
    RealtimeMeter meter(realtimeLoadPercent_, realtimeLateCount_, hostSampleRate_,
                        totalSamples, channels, diagnosticRecords,
                        diagnosticGuard.enabled ? &diagnosticCallbackRecordCount_ : nullptr,
                        diagnosticGuard.enabled ? diagnosticRecords_.size() : 0u,
                        diagnosticSynthNs, diagnosticResamplerNs,
                        midiEventCount_, midiCountAtStart);

    if (channels == 0 || totalSamples == 0) {
        midiMessages.clear();
        return;
    }

    // This is an instrument: ignore any host input and always overwrite every output channel.
    for (int ch = 0; ch < channels; ++ch)
        buffer.clear(ch, 0, totalSamples);

    const int slotIndex = acquireActiveSlot();
    if (slotIndex < 0) {
        activeNoteCount_.store(0, std::memory_order_relaxed);
        outputPeak_.store(0.0f, std::memory_order_relaxed);
        midiMessages.clear();
        return;
    }

    auto& slot = slots_[static_cast<size_t>(slotIndex)];
    if (diagnosticGuard.enabled &&
        diagnosticResetPending_.exchange(false, std::memory_order_acq_rel)) {
        // Reset on the audio thread at a callback boundary: never touch the live SSM or
        // interpolator concurrently from the UI/message thread. This removes any held
        // notes and long release tails before the 2-second idle-noise measurement.
        slot.synth.reset();
        slot.resampler.reset();
        slot.resamplePosition = 1.0;
        std::fill_n(previousVirtualNotes_, 128, uint8_t(0));
        for (auto& note : virtualNotes_)
            note.store(0, std::memory_order_relaxed);
        lastAudioSlot_ = slotIndex;
        diagnosticStateResetDone_.store(true, std::memory_order_release);
    }
    if (midiResetPending_.exchange(false, std::memory_order_acq_rel)) {
        slot.synth.resetMidi(); // clear keys and pedals; the recurrent audio tail continues to decay
        for (auto& note : virtualNotes_) note.store(0, std::memory_order_relaxed);
        std::fill_n(previousVirtualNotes_, 128, uint8_t(0));
        activeNoteCount_.store(0, std::memory_order_relaxed);
    }

    if (lastAudioSlot_ != slotIndex) {
        std::fill_n(previousVirtualNotes_, 128, uint8_t(0));
        lastAudioSlot_ = slotIndex;
    }

    const double ratio = static_cast<double>(slot.model.sampleRate) / hostSampleRate_;
    if (!std::isfinite(ratio) || ratio <= 0.0 || ratio > static_cast<double>(kMaxSourceRatio)) {
        releaseActiveSlot(slotIndex);
        midiMessages.clear();
        return;
    }

    auto* output = buffer.getWritePointer(0);
    int blockStart = 0;

    while (blockStart < totalSamples) {
        const int blockSamples = juce::jmin(maxBlockSize_, totalSamples - blockStart);
        double position = slot.resamplePosition;
        int sourceSamples = 0;

        // Mirror JUCE's streaming interpolator input-consumption schedule. This lets us
        // translate host MIDI offsets into engine-rate offsets without allocating or
        // generating samples beyond the current host block.
        for (int i = 0; i < blockSamples; ++i) {
            // An event at this host sample must be applied before the next engine-rate
            // sample is consumed by the interpolator.
            hostToSource_[static_cast<size_t>(i)] = sourceSamples;
            while (position >= 1.0) {
                position -= 1.0;
                ++sourceSamples;
            }
            position += ratio;
        }

        int eventCount = 0;
        uint32_t eventOrder = 0;
        auto addEvent = [&](int sourceOffset, uint8_t status,
                            uint8_t data1, uint8_t data2) -> bool {
            if (eventCount >= kMaxMidiEvents) {
                droppedMidiEvents_.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
            queuedMidiEvents_[static_cast<size_t>(eventCount++)] =
                {sourceOffset, eventOrder++, status, data1, data2};
            lastMidiEvent_.store((static_cast<uint32_t>(status) << 16) |
                                 (static_cast<uint32_t>(data1) << 8) |
                                  static_cast<uint32_t>(data2), std::memory_order_relaxed);
            midiEventCount_.fetch_add(1, std::memory_order_relaxed);
            return true;
        };

        const int channelFilter = midiChannelFilter_.load(std::memory_order_relaxed);
        if (!diagnosticGuard.enabled) {
            for (const auto metadata : midiMessages) {
                const int hostOffset = metadata.samplePosition;
                if (hostOffset < blockStart || hostOffset >= blockStart + blockSamples) continue;

                const auto& message = metadata.getMessage();
                const auto* raw = message.getRawData();
                const int rawBytes = message.getRawDataSize();
                if (raw == nullptr || rawBytes <= 0 || (raw[0] & 0x80u) == 0) continue;

                const uint8_t status = raw[0];
                if (status >= 0xf0) continue;
                const int messageChannel = static_cast<int>(status & 0x0fu) + 1;
                if (channelFilter != 0 && messageChannel != channelFilter) continue;

                const uint8_t data1 = rawBytes > 1 ? static_cast<uint8_t>(raw[1] & 0x7fu) : 0;
                const uint8_t data2 = rawBytes > 2 ? static_cast<uint8_t>(raw[2] & 0x7fu) : 0;
                const int localOffset = hostOffset - blockStart;
                addEvent(hostToSource_[static_cast<size_t>(localOffset)], status, data1, data2);
            }
        }

        // The virtual keyboard is disabled during the automated deterministic test.
        if (!diagnosticGuard.enabled && blockStart == 0) {
            const int sourceOffset = hostToSource_[0];
            const uint8_t virtualChannel = static_cast<uint8_t>(
                (channelFilter == 0 ? 0 : channelFilter - 1) & 0x0f);
            for (int note = 0; note < 128; ++note) {
                const uint8_t velocity = virtualNotes_[static_cast<size_t>(note)].load(std::memory_order_relaxed);
                const uint8_t previous = previousVirtualNotes_[note];
                if (velocity == previous) continue;
                if (previous != 0)
                    addEvent(sourceOffset, static_cast<uint8_t>(0x80u | virtualChannel),
                             static_cast<uint8_t>(note), 0);
                if (velocity != 0)
                    addEvent(sourceOffset, static_cast<uint8_t>(0x90u | virtualChannel),
                             static_cast<uint8_t>(note), velocity);
                previousVirtualNotes_[note] = velocity;
            }
        }

        if (diagnosticGuard.enabled) {
            const uint64_t hostBlockStart = diagnosticHostFramePosition_ +
                                            static_cast<uint64_t>(blockStart);
            const uint64_t hostBlockEnd = hostBlockStart + static_cast<uint64_t>(blockSamples);

            if (diagnosticMidiMode_.load(std::memory_order_relaxed)) {
                // The pre-parsed, sorted MIDI schedule is immutable during capture.
                // Only fixed-size event buffers and indices are touched on this thread.
                const uint64_t loopFrames = diagnosticMidiLoopDurationFrames_;
                const uint64_t playbackFrames = diagnosticMidiPlaybackFrames_;
                while (loopFrames > 0 && !diagnosticMidiEvents_.empty()) {
                    if (diagnosticMidiEventIndex_ >= diagnosticMidiEvents_.size()) {
                        diagnosticMidiEventIndex_ = 0;
                        ++diagnosticMidiLoopIndex_;
                        diagnosticMidiLoopsCompleted_.store(
                            diagnosticMidiLoopIndex_, std::memory_order_relaxed);
                    }

                    const auto& midiEvent = diagnosticMidiEvents_[diagnosticMidiEventIndex_];
                    const uint64_t eventFrame =
                        diagnosticMidiLoopIndex_ * loopFrames + midiEvent.sampleFrame;
                    if (eventFrame >= playbackFrames || eventFrame >= hostBlockEnd)
                        break;

                    if (eventFrame >= hostBlockStart) {
                        const int hostOffset = static_cast<int>(eventFrame - hostBlockStart);
                        if (addEvent(hostToSource_[static_cast<size_t>(hostOffset)],
                                     midiEvent.status, midiEvent.data1, midiEvent.data2)) {
                            diagnosticMidiScheduledEvents_.fetch_add(
                                1, std::memory_order_relaxed);
                        }
                    }
                    ++diagnosticMidiEventIndex_;
                }

                // At the exact end of the one-minute run, release sustain/sostenuto,
                // silence each channel and reset controllers. Two more seconds are
                // then recorded to capture the natural recurrent release tail.
                const uint64_t stopFrame = playbackFrames;
                if (!diagnosticMidiAllSoundsOffSent_ &&
                    stopFrame >= hostBlockStart && stopFrame < hostBlockEnd) {
                    const int hostOffset = static_cast<int>(stopFrame - hostBlockStart);
                    const int sourceOffset = hostToSource_[static_cast<size_t>(hostOffset)];
                    for (int channel = 0; channel < 16; ++channel) {
                        const uint8_t status = static_cast<uint8_t>(0xb0u | channel);
                        addEvent(sourceOffset, status, 64, 0);
                        addEvent(sourceOffset, status, 66, 0);
                        addEvent(sourceOffset, status, 67, 0);
                        addEvent(sourceOffset, status, 120, 0);
                        addEvent(sourceOffset, status, 121, 0);
                    }
                    diagnosticMidiAllSoundsOffSent_ = true;
                }
            } else {
                static constexpr DiagnosticCue cues[] = {
                    {2000, 0x90, 36, 100}, {2850, 0x80, 36, 0}, // C2
                    {3300, 0x90, 60, 100}, {4150, 0x80, 60, 0}, // C4
                    {4600, 0x90, 84, 100}, {5450, 0x80, 84, 0}, // C6
                    {5900, 0x90, 48, 92}, {5900, 0x90, 52, 92}, {5900, 0x90, 55, 92},
                    {7150, 0x80, 48, 0},  {7150, 0x80, 52, 0},  {7150, 0x80, 55, 0},
                    {7600, 0x90, 60, 92}, {7850, 0x80, 60, 0},
                    {7950, 0x90, 64, 92}, {8200, 0x80, 64, 0},
                    {8300, 0x90, 67, 92}, {8550, 0x80, 67, 0}
                };
                const uint64_t testRate = static_cast<uint64_t>(
                    diagnosticSampleRate_.load(std::memory_order_relaxed));
                while (diagnosticCueIndex_ < std::size(cues)) {
                    const auto& cue = cues[diagnosticCueIndex_];
                    const uint64_t cueFrame = testRate * cue.timeMs / 1000u;
                    if (cueFrame >= hostBlockEnd) break;
                    if (cueFrame >= hostBlockStart) {
                        const int cueOffset = static_cast<int>(cueFrame - hostBlockStart);
                        addEvent(hostToSource_[static_cast<size_t>(cueOffset)],
                                 cue.status, cue.note, cue.velocity);
                    }
                    ++diagnosticCueIndex_;
                }
            }
        }

        // Merge physical, virtual and diagnostic events by engine-sample offset. The sequence number
        // preserves MIDI-buffer order for equal offsets; no allocation or lock is used.
        auto first = queuedMidiEvents_.begin();
        auto last = first + eventCount;
        std::sort(first, last, [](const QueuedMidiEvent& a, const QueuedMidiEvent& b) {
            if (a.sampleOffset != b.sampleOffset) return a.sampleOffset < b.sampleOffset;
            return a.order < b.order;
        });
        for (int i = 0; i < eventCount; ++i) {
            const auto& queued = queuedMidiEvents_[static_cast<size_t>(i)];
            eventScratch_[static_cast<size_t>(i)] =
                {queued.sampleOffset, queued.status, queued.data1, queued.data2};
        }

        if (diagnosticGuard.enabled) {
            const auto synthStart = std::chrono::steady_clock::now();
            slot.synth.process(sourceScratch_.data(), sourceSamples, eventScratch_.data(), eventCount);
            diagnosticSynthNs += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - synthStart).count());
        } else {
            slot.synth.process(sourceScratch_.data(), sourceSamples, eventScratch_.data(), eventCount);
        }
        if (ratio == 1.0 && sourceSamples == blockSamples) {
            // Matched rates need no interpolation. Bypassing the resampler preserves the
            // model samples exactly and removes an unnecessary stateful filter from this path.
            std::copy_n(sourceScratch_.data(), blockSamples, output + blockStart);
            slot.resamplePosition = position;
        } else {
            int consumed = 0;
            if (diagnosticGuard.enabled) {
                const auto resamplerStart = std::chrono::steady_clock::now();
                consumed = slot.resampler.process(ratio, sourceScratch_.data(),
                                                  output + blockStart, blockSamples);
                diagnosticResamplerNs += static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - resamplerStart).count());
            } else {
                consumed = slot.resampler.process(ratio, sourceScratch_.data(),
                                                  output + blockStart, blockSamples);
            }
            if (consumed != sourceSamples) {
                // A phase mismatch here can create a discontinuity at the next block.
                // Count it so it is visible in the diagnostic LCD instead of hiding it.
                resamplerResetCount_.fetch_add(1, std::memory_order_relaxed);
                slot.resampler.reset();
                slot.resamplePosition = 1.0;
            } else {
                slot.resamplePosition = position;
            }
        }
        blockStart += blockSamples;
    }

    // Smooth master gain in the audio thread to avoid zipper noise, then publish a peak meter.
    const float targetGain = masterGain_.load(std::memory_order_relaxed) *
                             slot.outputCalibrationGain;
    float gain = currentGain_;
    float blockPeak = 0.0f;
    for (int i = 0; i < totalSamples; ++i) {
        gain += (targetGain - gain) * gainSmoothingCoeff_;
        const float sample = output[i] * gain;
        output[i] = sample;
        blockPeak = juce::jmax(blockPeak, std::abs(sample));
    }
    currentGain_ = gain;
    outputPeak_.store(blockPeak, std::memory_order_relaxed);
    activeNoteCount_.store(slot.synth.midi().activeKeys(), std::memory_order_relaxed);

    for (int ch = 1; ch < channels; ++ch)
        buffer.copyFrom(ch, 0, buffer, 0, 0, totalSamples);

    midiMessages.clear();
    releaseActiveSlot(slotIndex);

    if (diagnosticGuard.enabled) {
        const size_t captured = diagnosticCapturedFrames_.load(std::memory_order_relaxed);
        const size_t target = diagnosticTargetFrames_.load(std::memory_order_relaxed);
        const size_t framesToCopy = juce::jmin(static_cast<size_t>(totalSamples),
                                                target > captured ? target - captured : size_t{0});
        const auto* left = buffer.getReadPointer(0);
        const auto* right = channels > 1 ? buffer.getReadPointer(1) : left;
        float* destination = diagnosticAudio_.data() + captured * 2u;
        for (size_t i = 0; i < framesToCopy; ++i) {
            destination[i * 2u] = left[i];
            destination[i * 2u + 1u] = right[i];
        }
        const size_t completedFrames = captured + framesToCopy;
        diagnosticCapturedFrames_.store(completedFrames, std::memory_order_release);
        diagnosticHostFramePosition_ += static_cast<uint64_t>(totalSamples);
        if (completedFrames >= target) {
            diagnosticStatus_.store(DiagnosticStatus::completed, std::memory_order_release);
            diagnosticCaptureActive_.store(false, std::memory_order_release);
        }
    }
}

void PianoSSMProcessor::tryLoadDefaultBank() {
    const auto moduleFile = getCurrentPluginModuleFile();
    const auto moduleDirectory = moduleFile.getParentDirectory();

    // A Windows VST3 binary lives at:
    // <bundle>\\Contents\\x86_64-win\\Piano-SSM.vst3
    // The packaged model bank is stored at:
    // <bundle>\\Contents\\Resources\\PianoSSM_Bank.pssmb
    const auto vst3Resources = moduleDirectory.getParentDirectory()
                                   .getChildFile("Resources")
                                   .getChildFile("PianoSSM_Bank.pssmb");
    const auto besideModule = moduleDirectory.getChildFile("PianoSSM_Bank.pssmb");
    const auto appData = juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory)
                             .getChildFile("PianoSSM").getChildFile("PianoSSM_Bank.pssmb");

    for (const auto& candidate : {vst3Resources, besideModule, appData}) {
        if (!candidate.existsAsFile())
            continue;
        juce::String ignored;
        if (loadModelBank(candidate, ignored))
            return;
    }
}

bool PianoSSMProcessor::loadModelBank(const juce::File& file, juce::String& error) {
    if (!file.existsAsFile() || file.getFileExtension().compareIgnoreCase(".pssmb") != 0) {
        error = "Choose a valid PianoSSM_Bank.pssmb file.";
        return false;
    }

    pssm::ModelBank nextBank;
    std::string loadError;
    if (!nextBank.open(file.getFullPathName().toStdString(), loadError)) {
        error = loadError;
        return false;
    }

    bank_ = std::move(nextBank);
    {
        const juce::ScopedLock lock(stateLock_);
        bankFile_ = file;
    }

    auto size = getSelectedSize();
    auto rate = getSelectedSampleRate();
    auto year = getSelectedYear();
    if (bank_.find(size, rate) < 0) {
        size = pssm::ModelSize::L;
        rate = 44100;
        year = 2018;
    }
    if (bank_.find(size, rate) < 0 && bank_.count() > 0) {
        const auto* first = bank_.choice(0);
        size = first->size;
        rate = first->sampleRate;
        year = first->years[0];
    }
    return selectModel(size, rate, year, error);
}

bool PianoSSMProcessor::selectModel(pssm::ModelSize size, int sampleRate, uint32_t year, juce::String& error) {
    const int bankIndex = bank_.find(size, sampleRate);
    if (bankIndex < 0) {
        error = "The selected model is not present in the loaded model bank.";
        return false;
    }
    const auto* choice = bank_.choice(static_cast<size_t>(bankIndex));
    if (choice == nullptr) {
        error = "The selected model index is invalid.";
        return false;
    }
    const int head = choice->headIndexForYear(year);
    if (head < 0) {
        error = "The selected year head is not present in this model.";
        return false;
    }

    const int active = activeSlot_.load(std::memory_order_acquire);
    int target = -1;
    for (int i = 0; i < kRuntimeSlots; ++i) {
        if (i == active) continue;
        if (slots_[static_cast<size_t>(i)].readers.load(std::memory_order_acquire) == 0) {
            target = i;
            break;
        }
    }
    if (target < 0) {
        error = "The audio engine is switching models. Please apply the selection again.";
        return false;
    }

    auto& slot = slots_[static_cast<size_t>(target)];
    std::string modelError;
    if (!bank_.load(static_cast<size_t>(bankIndex), slot.model, modelError)) {
        error = modelError;
        return false;
    }
    const auto kernel = pssm::cpuFeatures().usable() ? pssm::Kernel::AVX2FMA3 : pssm::Kernel::Scalar;
    if (!slot.synth.prepare(&slot.model, kernel, true)) {
        error = "Failed to initialise the selected SSM model.";
        return false;
    }
    slot.synth.setHead(head);
    slot.resampler.reset();
    slot.resamplePosition = 1.0;

    slot.outputCalibrationGain = calibrateOutputGain(slot.synth, slot.model);
    autoGainLinear_.store(slot.outputCalibrationGain, std::memory_order_relaxed);
    activeSlot_.store(target, std::memory_order_release);
    setLatencySamples(calculateResamplerLatencySamples(sampleRate, static_cast<double>(
        hostSampleRateDisplay_.load(std::memory_order_relaxed))));
    selectedSize_.store(static_cast<int>(size), std::memory_order_relaxed);
    selectedSampleRate_.store(sampleRate, std::memory_order_relaxed);
    selectedYear_.store(year, std::memory_order_relaxed);
    error.clear();
    return true;
}

std::vector<pssm::ModelChoice> PianoSSMProcessor::getModelChoices() const {
    std::vector<pssm::ModelChoice> choices;
    choices.reserve(bank_.count());
    for (size_t i = 0; i < bank_.count(); ++i)
        if (const auto* choice = bank_.choice(i)) choices.push_back(*choice);
    return choices;
}

juce::String PianoSSMProcessor::getBankPath() const {
    const juce::ScopedLock lock(stateLock_);
    return bankFile_.getFullPathName();
}

pssm::ModelSize PianoSSMProcessor::getSelectedSize() const noexcept {
    const int value = selectedSize_.load(std::memory_order_relaxed);
    if (value == static_cast<int>(pssm::ModelSize::XL)) return pssm::ModelSize::XL;
    if (value == static_cast<int>(pssm::ModelSize::S)) return pssm::ModelSize::S;
    return pssm::ModelSize::L;
}

void PianoSSMProcessor::setVirtualNote(int note, uint8_t velocity) noexcept {
    if (note >= 0 && note < 128)
        virtualNotes_[static_cast<size_t>(note)].store(static_cast<uint8_t>(velocity & 0x7fu),
                                                       std::memory_order_relaxed);
}

void PianoSSMProcessor::setMidiChannelFilter(int channel) noexcept {
    const int clamped = juce::jlimit(0, 16, channel);
    const int previous = midiChannelFilter_.exchange(clamped, std::memory_order_acq_rel);
    if (previous != clamped)
        midiResetPending_.store(true, std::memory_order_release);
}

void PianoSSMProcessor::getStateInformation(juce::MemoryBlock& destData) {
    juce::XmlElement xml("PSSMState");
    xml.setAttribute("bank", getBankPath());
    xml.setAttribute("size", selectedSize_.load(std::memory_order_relaxed));
    xml.setAttribute("sampleRate", selectedSampleRate_.load(std::memory_order_relaxed));
    xml.setAttribute("year", static_cast<int>(selectedYear_.load(std::memory_order_relaxed)));
    xml.setAttribute("masterGain", static_cast<double>(masterGain_.load(std::memory_order_relaxed)));
    xml.setAttribute("midiChannel", midiChannelFilter_.load(std::memory_order_relaxed));
    copyXmlToBinary(xml, destData);
}

void PianoSSMProcessor::setStateInformation(const void* data, int sizeInBytes) {
    std::unique_ptr<juce::XmlElement> xml(getXmlFromBinary(data, sizeInBytes));
    if (xml == nullptr || !xml->hasTagName("PSSMState")) return;

    setMasterGain(static_cast<float>(xml->getDoubleAttribute("masterGain", 1.0)));
    setMidiChannelFilter(xml->getIntAttribute("midiChannel", 0));
    const juce::File bankFile(xml->getStringAttribute("bank"));
    const auto sizeValue = xml->getIntAttribute("size", static_cast<int>(pssm::ModelSize::L));
    const auto size = sizeValue == static_cast<int>(pssm::ModelSize::XL) ? pssm::ModelSize::XL
                     : (sizeValue == static_cast<int>(pssm::ModelSize::S) ? pssm::ModelSize::S : pssm::ModelSize::L);
    const int rate = xml->getIntAttribute("sampleRate", 44100);
    const uint32_t year = static_cast<uint32_t>(xml->getIntAttribute("year", 2018));
    if (bankFile.existsAsFile()) {
        juce::String error;
        if (loadModelBank(bankFile, error))
            selectModel(size, rate, year, error);
    }
}

juce::AudioProcessorEditor* PianoSSMProcessor::createEditor() {
    return new PianoSSMEditor(*this);
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() {
    return new PianoSSMProcessor();
}
