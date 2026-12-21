// Offline integration test for the complete JUCE processor path.
// It compares host 48 kHz rendering against the same 44.1 kHz model output
// passed through JUCE's WindowedSincInterpolator, with no audio device involved.
#include "PluginProcessor.h"

#include <array>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

struct Stats {
    double maxAbs = 0.0;
    double errorSq = 0.0;
    double referenceSq = 0.0;
    double outputSq = 0.0;

    void add(float actual, float expected) {
        const double error = std::fabs(static_cast<double>(actual) - expected);
        maxAbs = std::max(maxAbs, error);
        errorSq += error * error;
        referenceSq += static_cast<double>(expected) * expected;
        outputSq += static_cast<double>(actual) * actual;
    }

    double errorRms(size_t count) const {
        return count ? std::sqrt(errorSq / static_cast<double>(count)) : 0.0;
    }
    double referenceRms(size_t count) const {
        return count ? std::sqrt(referenceSq / static_cast<double>(count)) : 0.0;
    }
    double relativeRms(size_t count) const {
        const double r = referenceRms(count);
        return r > 0.0 ? errorRms(count) / r : errorRms(count);
    }
    double outputRms(size_t count) const {
        return count ? std::sqrt(outputSq / static_cast<double>(count)) : 0.0;
    }
};

bool writeFloatWav(const juce::File& file, const std::vector<float>& samples, int sampleRate) {
    if (samples.empty() || sampleRate <= 0)
        return false;

    juce::FileOutputStream stream(file);
    if (!stream.openedOk())
        return false;

    const uint32_t dataBytes = static_cast<uint32_t>(samples.size() * sizeof(float));
    auto put16 = [&stream](uint16_t value) {
        const uint8_t bytes[2] = {
            static_cast<uint8_t>(value & 0xffu),
            static_cast<uint8_t>((value >> 8) & 0xffu)
        };
        stream.write(bytes, sizeof(bytes));
    };
    auto put32 = [&stream](uint32_t value) {
        const uint8_t bytes[4] = {
            static_cast<uint8_t>(value & 0xffu),
            static_cast<uint8_t>((value >> 8) & 0xffu),
            static_cast<uint8_t>((value >> 16) & 0xffu),
            static_cast<uint8_t>((value >> 24) & 0xffu)
        };
        stream.write(bytes, sizeof(bytes));
    };

    stream.write("RIFF", 4);
    put32(36u + dataBytes);
    stream.write("WAVE", 4);
    stream.write("fmt ", 4);
    put32(16u);
    put16(3u);   // IEEE float
    put16(1u);   // mono
    put32(static_cast<uint32_t>(sampleRate));
    put32(static_cast<uint32_t>(sampleRate) * sizeof(float));
    put16(sizeof(float));
    put16(32u);
    stream.write("data", 4);
    put32(dataBytes);
    stream.write(samples.data(), static_cast<int>(dataBytes));
    return stream.getStatus().wasOk();
}

bool renderProcessor(const juce::File& bankFile,
                     pssm::ModelSize size,
                     int hostRate,
                     int blockSize,
                     std::vector<float>& output,
                     uint64_t& resamplerResets,
                     uint64_t& droppedMidi,
                     float& autoGainLinear,
                     std::string& error) {
    constexpr int note = 60;                 // C4
    constexpr int velocity = 100;
    constexpr int sourceDuration = 22050;    // 0.5 sec at 44.1 kHz
    constexpr int noteOffSource = 11025;     // 0.25 sec at 44.1 kHz
    const int totalSamples = hostRate == 44100 ? sourceDuration : 24000;
    const int noteOffHost = hostRate == 44100 ? noteOffSource : 12000;

    PianoSSMProcessor processor;
    juce::String loadError;
    if (!processor.loadModelBank(bankFile, loadError)) {
        error = "loadModelBank: " + loadError.toStdString();
        return false;
    }
    if (!processor.selectModel(size, 44100, 2018, loadError)) {
        error = "selectModel: " + loadError.toStdString();
        return false;
    }

    processor.setMasterGain(1.0f);
    autoGainLinear = processor.getAutoGainLinear();
    if (!std::isfinite(autoGainLinear) || autoGainLinear < 0.25f || autoGainLinear > 2.82f) {
        error = "invalid model output calibration gain: " + std::to_string(autoGainLinear);
        return false;
    }
    processor.prepareToPlay(static_cast<double>(hostRate), blockSize);
    const int expectedLatency = hostRate == 44100 ? 0 : static_cast<int>(std::lround(
        juce::WindowedSincInterpolator::getBaseLatency() * hostRate / 44100.0));
    if (processor.getLatencySamples() != expectedLatency) {
        error = "host latency report mismatch: got " + std::to_string(processor.getLatencySamples()) +
                ", expected " + std::to_string(expectedLatency);
        return false;
    }
    output.assign(static_cast<size_t>(totalSamples), 0.0f);

    for (int blockStart = 0; blockStart < totalSamples;) {
        const int count = std::min(blockSize, totalSamples - blockStart);
        juce::AudioBuffer<float> audio(2, count);
        juce::MidiBuffer midi;

        if (blockStart == 0)
            midi.addEvent(juce::MidiMessage::noteOn(1, note, static_cast<juce::uint8>(velocity)), 0);

        if (noteOffHost >= blockStart && noteOffHost < blockStart + count)
            midi.addEvent(juce::MidiMessage::noteOff(1, note), noteOffHost - blockStart);

        processor.processBlock(audio, midi);
        const float* rendered = audio.getReadPointer(0);
        std::copy_n(rendered, count, output.data() + blockStart);
        blockStart += count;
    }

    resamplerResets = processor.getResamplerResetCount();
    droppedMidi = processor.getDroppedMidiEventCount();
    if (processor.getMidiEventCount() != 2) {
        error = "expected exactly two MIDI events, got " +
                std::to_string(processor.getMidiEventCount());
        return false;
    }
    if (processor.getActiveNoteCount() != 0) {
        error = "note remained active after note-off";
        return false;
    }
    return true;
}

bool runCase(const juce::File& bankFile,
             pssm::ModelSize size,
             int blockSize,
             const juce::File& outputDir,
             std::ofstream& report) {
    std::vector<float> source441;
    std::vector<float> actual480;
    uint64_t resets441 = 0, dropped441 = 0, resets480 = 0, dropped480 = 0;
    float autoGain441 = 1.0f, autoGain480 = 1.0f;
    std::string error;

    if (!renderProcessor(bankFile, size, 44100, blockSize, source441,
                         resets441, dropped441, autoGain441, error)) {
        std::fprintf(stderr, "FAIL %s block=%d host=44100: %s\n",
                     pssm::modelSizeName(size), blockSize, error.c_str());
        return false;
    }
    if (!renderProcessor(bankFile, size, 48000, blockSize, actual480,
                         resets480, dropped480, autoGain480, error)) {
        std::fprintf(stderr, "FAIL %s block=%d host=48000: %s\n",
                     pssm::modelSizeName(size), blockSize, error.c_str());
        return false;
    }

    std::vector<float> expected480(actual480.size(), 0.0f);
    juce::WindowedSincInterpolator referenceResampler;
    const int consumed = referenceResampler.process(
        44100.0 / 48000.0, source441.data(), expected480.data(),
        static_cast<int>(expected480.size()));

    Stats stats;
    bool finite = true;
    for (size_t i = 0; i < actual480.size(); ++i) {
        finite &= std::isfinite(actual480[i]) && std::isfinite(expected480[i]);
        stats.add(actual480[i], expected480[i]);
    }

    const size_t count = actual480.size();
    const bool countersOk = resets441 == 0 && dropped441 == 0 &&
                            resets480 == 0 && dropped480 == 0;
    const bool sampleCountOk = consumed == static_cast<int>(source441.size());
    // The two paths use the same float samples and same JUCE interpolator. A small
    // tolerance allows compiler-level differences, but a phase jump must fail clearly.
    const bool audioOk = finite && stats.maxAbs < 2.0e-6 && stats.relativeRms(count) < 2.0e-5;
    const bool calibrationConsistent = std::abs(autoGain441 - autoGain480) < 1.0e-6f;
    const bool ok = countersOk && sampleCountOk && audioOk && calibrationConsistent;

    const juce::String sizeName(pssm::modelSizeName(size));
    const juce::String stem = juce::String("host48_") + sizeName + "_block" + juce::String(blockSize);
    const bool wavsOk =
        writeFloatWav(outputDir.getChildFile(stem + "_host441.wav"), source441, 44100) &&
        writeFloatWav(outputDir.getChildFile(stem + "_host480.wav"), actual480, 48000) &&
        writeFloatWav(outputDir.getChildFile(stem + "_expected480.wav"), expected480, 48000);

    const float autoGainDb = 20.0f * std::log10(autoGain441);
    std::printf("[%s] %s block=%d consumed=%d/%zu maxDiff=%.3e relRms=%.3e "
                "outRms=%.6g autoGain=%+.2f dB resets=%llu dropped=%llu wavs=%s\n",
                ok && wavsOk ? "PASS" : "FAIL", sizeName.toRawUTF8(), blockSize,
                consumed, source441.size(), stats.maxAbs, stats.relativeRms(count),
                stats.outputRms(count), autoGainDb,
                static_cast<unsigned long long>(resets480),
                static_cast<unsigned long long>(dropped480), wavsOk ? "saved" : "write-error");

    report << "{\"size\":\"" << sizeName.toStdString() << "\",\"block_size\":" << blockSize
           << ",\"source_samples\":" << source441.size()
           << ",\"host_samples\":" << actual480.size()
           << ",\"resampler_consumed\":" << consumed
           << ",\"max_abs_error\":" << stats.maxAbs
           << ",\"relative_rms_error\":" << stats.relativeRms(count)
           << ",\"output_rms\":" << stats.outputRms(count)
           << ",\"auto_gain_linear\":" << autoGain441
           << ",\"auto_gain_db\":" << autoGainDb
           << ",\"calibration_consistent\":" << (calibrationConsistent ? "true" : "false")
           << ",\"resets_441\":" << resets441
           << ",\"resets_480\":" << resets480
           << ",\"dropped_midi_441\":" << dropped441
           << ",\"dropped_midi_480\":" << dropped480
           << ",\"finite\":" << (finite ? "true" : "false")
           << ",\"wavs_saved\":" << (wavsOk ? "true" : "false")
           << ",\"passed\":" << (ok && wavsOk ? "true" : "false") << "}\n";

    return ok && wavsOk;
}



struct FullRangeSweepEvent {
    int sample = 0;
    int note = 0;
    bool noteOn = false;
};

bool runFullRange88Case(const juce::File& bankFile,
                        pssm::ModelSize size,
                        int hostRate,
                        int blockSize,
                        const juce::File& outputDir,
                        std::ofstream& report) {
    constexpr int firstNote = 21;       // A0
    constexpr int lastNote = 108;       // C8
    constexpr int noteIntervalMs = 55;  // rapid, consecutive key strikes
    constexpr int noteLengthMs = 40;    // short held duration, then release
    constexpr int attackTrimMs = 5;
    constexpr int releaseTailMs = 600;
    constexpr int velocity = 127;

    std::array<int, 88> sequence{};
    for (int i = 0; i < static_cast<int>(sequence.size()); ++i)
        sequence[static_cast<size_t>(i)] = firstNote + i;

    const int stepSamples = static_cast<int>(std::lround(
        static_cast<double>(hostRate) * noteIntervalMs / 1000.0));
    const int noteLengthSamples = static_cast<int>(std::lround(
        static_cast<double>(hostRate) * noteLengthMs / 1000.0));
    const int sweepEnd = stepSamples * static_cast<int>(sequence.size());
    const int totalSamples = sweepEnd +
        static_cast<int>(std::lround(hostRate * releaseTailMs / 1000.0));

    std::vector<FullRangeSweepEvent> events;
    events.reserve(sequence.size() * 2u);
    for (size_t i = 0; i < sequence.size(); ++i) {
        const int onset = static_cast<int>(i) * stepSamples;
        events.push_back({onset, sequence[i], true});
        events.push_back({onset + noteLengthSamples, sequence[i], false});
    }

    PianoSSMProcessor processor;
    juce::String loadError;
    if (!processor.loadModelBank(bankFile, loadError) ||
        !processor.selectModel(size, 44100, 2018, loadError)) {
        std::fprintf(stderr, "88-key sweep setup failed (%s / %d Hz): %s\n",
                     pssm::modelSizeName(size), hostRate, loadError.toRawUTF8());
        return false;
    }

    processor.setMasterGain(1.0f);
    const float autoGain = processor.getAutoGainLinear();
    if (!std::isfinite(autoGain) || autoGain < 0.25f || autoGain > 2.82f) {
        std::fprintf(stderr, "88-key sweep has invalid automatic gain (%s): %.6g\n",
                     pssm::modelSizeName(size), autoGain);
        return false;
    }

    processor.prepareToPlay(static_cast<double>(hostRate), blockSize);
    const int expectedLatency = hostRate == 44100 ? 0 : static_cast<int>(std::lround(
        juce::WindowedSincInterpolator::getBaseLatency() * hostRate / 44100.0));
    if (processor.getLatencySamples() != expectedLatency) {
        std::fprintf(stderr, "88-key sweep latency mismatch (%s / %d Hz)\n",
                     pssm::modelSizeName(size), hostRate);
        return false;
    }

    std::vector<float> output(static_cast<size_t>(totalSamples), 0.0f);
    size_t nextEvent = 0;
    for (int blockStart = 0; blockStart < totalSamples;) {
        const int count = std::min(blockSize, totalSamples - blockStart);
        juce::AudioBuffer<float> audio(2, count);
        juce::MidiBuffer midi;

        while (nextEvent < events.size() &&
               events[nextEvent].sample < blockStart + count) {
            const auto& event = events[nextEvent];
            if (event.sample < blockStart) {
                std::fprintf(stderr, "88-key MIDI scheduler missed event at sample %d\n",
                             event.sample);
                return false;
            }

            const auto message = event.noteOn
                ? juce::MidiMessage::noteOn(1, event.note,
                                            static_cast<juce::uint8>(velocity))
                : juce::MidiMessage::noteOff(1, event.note);
            midi.addEvent(message, event.sample - blockStart);
            ++nextEvent;
        }

        processor.processBlock(audio, midi);
        std::copy_n(audio.getReadPointer(0), count, output.data() + blockStart);
        blockStart += count;
    }

    bool finite = true;
    double squareSum = 0.0;
    double peak = 0.0;
    double maxAdjacentDelta = 0.0;
    for (size_t i = 0; i < output.size(); ++i) {
        const double sample = output[i];
        finite &= std::isfinite(sample);
        squareSum += sample * sample;
        peak = std::max(peak, std::abs(sample));
        if (i != 0)
            maxAdjacentDelta = std::max(
                maxAdjacentDelta, std::abs(sample - static_cast<double>(output[i - 1])));
    }
    const double rms = output.empty() ? 0.0 :
        std::sqrt(squareSum / static_cast<double>(output.size()));

    // Measure a short interior window for every key. This is a signal-activity
    // guard, not an isolated-note timbre measurement: natural release tails overlap
    // because the purpose of this test is to stress a fast full-range performance.
    const int attackTrimSamples = static_cast<int>(std::lround(
        hostRate * attackTrimMs / 1000.0));
    double minimumNoteWindowRms = std::numeric_limits<double>::infinity();
    int minimumNote = firstNote;
    for (size_t i = 0; i < sequence.size(); ++i) {
        const int onset = static_cast<int>(i) * stepSamples;
        const int begin = onset + attackTrimSamples;
        const int end = onset + noteLengthSamples;
        double noteSquareSum = 0.0;
        for (int sample = begin; sample < end; ++sample) {
            const double value = output[static_cast<size_t>(sample)];
            noteSquareSum += value * value;
        }
        const double windowRms = end > begin
            ? std::sqrt(noteSquareSum / static_cast<double>(end - begin)) : 0.0;
        if (windowRms < minimumNoteWindowRms) {
            minimumNoteWindowRms = windowRms;
            minimumNote = sequence[i];
        }
    }

    const uint64_t resamplerResets = processor.getResamplerResetCount();
    const uint64_t droppedMidi = processor.getDroppedMidiEventCount();
    const uint64_t receivedMidi = processor.getMidiEventCount();
    const int activeNotesAfter = processor.getActiveNoteCount();
    const bool allEventsAccepted = nextEvent == events.size() &&
                                   receivedMidi == events.size() * 1u;
    const bool countersOk = resamplerResets == 0 && droppedMidi == 0 &&
                            activeNotesAfter == 0;
    const bool signalOk = finite && rms > 1.0e-5 && minimumNoteWindowRms > 1.0e-6 &&
                          peak < 1.0 && maxAdjacentDelta < 1.0;
    const bool testOk = allEventsAccepted && countersOk && signalOk;

    const juce::String sizeName(pssm::modelSizeName(size));
    const juce::String stem = "full_range88_" + sizeName + "_host" +
                              juce::String(hostRate) + "_block" +
                              juce::String(blockSize);
    const bool wavSaved = writeFloatWav(outputDir.getChildFile(stem + ".wav"),
                                        output, hostRate);
    const bool passed = testOk && wavSaved;
    const double autoGainDb = 20.0 * std::log10(autoGain);

    std::printf("[%s] full-range 88-key %s host=%d block=%d notes=88 velocity=%d "
                "events=%llu rms=%.6g minWindowRms=%.6g@MIDI%d peak=%.6g "
                "maxDelta=%.6g autoGain=%+.2f dB resets=%llu dropped=%llu wav=%s\n",
                passed ? "PASS" : "FAIL", sizeName.toRawUTF8(), hostRate, blockSize,
                velocity, static_cast<unsigned long long>(receivedMidi), rms,
                minimumNoteWindowRms, minimumNote, peak, maxAdjacentDelta, autoGainDb,
                static_cast<unsigned long long>(resamplerResets),
                static_cast<unsigned long long>(droppedMidi),
                wavSaved ? "saved" : "write-error");

    report << "{\"test\":\"full_range_88_key_sweep\",\"size\":\""
           << sizeName.toStdString() << "\",\"engine_rate\":44100"
           << ",\"host_rate\":" << hostRate
           << ",\"block_size\":" << blockSize
           << ",\"first_note\":21,\"last_note\":108,\"note_count\":88"
           << ",\"velocity\":" << velocity
           << ",\"note_interval_ms\":" << noteIntervalMs
           << ",\"note_length_ms\":" << noteLengthMs
           << ",\"sweep_seconds\":"
           << static_cast<double>(sweepEnd) / static_cast<double>(hostRate)
           << ",\"midi_events\":" << receivedMidi
           << ",\"all_events_accepted\":" << (allEventsAccepted ? "true" : "false")
           << ",\"output_rms\":" << rms
           << ",\"minimum_note_window_rms\":" << minimumNoteWindowRms
           << ",\"minimum_note_midi\":" << minimumNote
           << ",\"peak\":" << peak
           << ",\"max_adjacent_delta\":" << maxAdjacentDelta
           << ",\"automatic_gain_linear\":" << autoGain
           << ",\"automatic_gain_db\":" << autoGainDb
           << ",\"resampler_resets\":" << resamplerResets
           << ",\"dropped_midi\":" << droppedMidi
           << ",\"active_notes_after\":" << activeNotesAfter
           << ",\"finite\":" << (finite ? "true" : "false")
           << ",\"wav_saved\":" << (wavSaved ? "true" : "false")
           << ",\"passed\":" << (passed ? "true" : "false") << "}\n";
    return passed;
}

bool runFullRange88Tests(const juce::File& bankFile,
                         const juce::File& outputDir,
                         std::ofstream& report) {
    bool allPassed = true;
    // Sweep the complete piano, A0 through C8, once in ascending order.
    // Each strike uses velocity 127 and short note intervals. Exercise the
    // 448-sample block observed in the user's DirectSound capture as well as
    // an irregular 1537-sample block that moves many events across callbacks.
    for (const auto size : {pssm::ModelSize::S,
                            pssm::ModelSize::L,
                            pssm::ModelSize::XL}) {
        for (const int hostRate : {44100, 48000}) {
            for (const int blockSize : {448, 1537})
                allPassed &= runFullRange88Case(
                    bankFile, size, hostRate, blockSize, outputDir, report);
        }
    }
    return allPassed;
}


bool runToneQualityTest(std::ofstream& report) {
    constexpr int sourceRate = 44100;
    constexpr int hostRate = 48000;
    constexpr int sourceCount = sourceRate;
    constexpr int hostCount = hostRate;
    constexpr double speedRatio = static_cast<double>(sourceRate) / hostRate;
    constexpr double twoPi = 6.28318530717958647692;
    constexpr int compareStart = 512;
    constexpr int compareEnd = hostCount - 512;
    const double cyclesPerSample[] = {0.15, 0.20, 0.30, 0.40};

    std::vector<float> source(sourceCount);
    std::vector<float> lagrangeOutput(hostCount);
    std::vector<float> sincOutput(hostCount);
    bool allPassed = true;

    for (const double cycles : cyclesPerSample) {
        for (int i = 0; i < sourceCount; ++i)
            source[static_cast<size_t>(i)] =
                static_cast<float>(std::sin(twoPi * cycles * static_cast<double>(i)));

        juce::LagrangeInterpolator lagrange;
        juce::WindowedSincInterpolator sinc;
        const int lagrangeConsumed = lagrange.process(
            speedRatio, source.data(), lagrangeOutput.data(), hostCount);
        const int sincConsumed = sinc.process(
            speedRatio, source.data(), sincOutput.data(), hostCount);

        Stats lagrangeStats;
        Stats sincStats;
        double sinProjection = 0.0;
        double cosProjection = 0.0;
        for (int i = compareStart; i < compareEnd; ++i) {
            const double lagrangeTime = static_cast<double>(i) * speedRatio -
                                        juce::LagrangeInterpolator::getBaseLatency();
            const double sincTime = static_cast<double>(i) * speedRatio -
                                    juce::WindowedSincInterpolator::getBaseLatency();
            const double referencePhase = twoPi * cycles * sincTime;
            const float lagrangeExpected = static_cast<float>(
                std::sin(twoPi * cycles * lagrangeTime));
            const float sincExpected = static_cast<float>(std::sin(referencePhase));
            lagrangeStats.add(lagrangeOutput[static_cast<size_t>(i)], lagrangeExpected);
            sincStats.add(sincOutput[static_cast<size_t>(i)], sincExpected);
            sinProjection += static_cast<double>(sincOutput[static_cast<size_t>(i)]) *
                             std::sin(referencePhase);
            cosProjection += static_cast<double>(sincOutput[static_cast<size_t>(i)]) *
                             std::cos(referencePhase);
        }

        const size_t compared = static_cast<size_t>(compareEnd - compareStart);
        const double projectionScale = 2.0 / static_cast<double>(compared);
        const double inPhaseGain = sinProjection * projectionScale;
        const double quadratureGain = cosProjection * projectionScale;
        const double measuredGain = std::hypot(inPhaseGain, quadratureGain);
        const double phaseErrorRadians = std::atan2(quadratureGain, inPhaseGain);
        const double frequencyHz = cycles * sourceRate;
        const bool sampleCountsOk = lagrangeConsumed == sourceCount && sincConsumed == sourceCount;
        // This records both the uncorrected response and gain/phase after removing
        // the nominal 100-input-sample latency. A 1.1% pass-band bound is explicit.
        const bool sincOk = sincStats.relativeRms(compared) < 1.1e-2 &&
                            std::abs(measuredGain - 1.0) < 1.1e-2 &&
                            std::abs(phaseErrorRadians) < 1.0e-3;
        const bool passed = sampleCountsOk && sincOk;
        allPassed &= passed;

        std::printf("[%s] tone %.1f Hz lagrangeRelRms=%.3e windowedSincRelRms=%.3e "
                    "sincGain=%.6f phase=%.3e rad consumed=%d/%d\n",
                    passed ? "PASS" : "FAIL", frequencyHz,
                    lagrangeStats.relativeRms(compared), sincStats.relativeRms(compared),
                    measuredGain, phaseErrorRadians, sincConsumed, sourceCount);

        report << "{\"tone_hz\":" << frequencyHz
               << ",\"lagrange_relative_rms_error\":" << lagrangeStats.relativeRms(compared)
               << ",\"windowed_sinc_relative_rms_error\":" << sincStats.relativeRms(compared)
               << ",\"windowed_sinc_gain\":" << measuredGain
               << ",\"windowed_sinc_phase_error_radians\":" << phaseErrorRadians
               << ",\"lagrange_consumed\":" << lagrangeConsumed
               << ",\"windowed_sinc_consumed\":" << sincConsumed
               << ",\"passed\":" << (passed ? "true" : "false") << "}\n";
    }
    return allPassed;
}


bool runMidiChannelFilterTest(const juce::File& bankFile, std::ofstream& report) {
    PianoSSMProcessor processor;
    juce::String error;
    bool ok = processor.loadModelBank(bankFile, error) &&
              processor.selectModel(pssm::ModelSize::XL, 44100, 2018, error);
    if (!ok) {
        std::fprintf(stderr, "MIDI filter setup failed: %s\\n", error.toRawUTF8());
        return false;
    }
    processor.prepareToPlay(44100.0, 256);

    auto process = [&](juce::MidiBuffer& midi) {
        juce::AudioBuffer<float> audio(2, 256);
        processor.processBlock(audio, midi);
    };

    processor.setMidiChannelFilter(2); // one-based channel 2
    juce::MidiBuffer wrongChannel;
    wrongChannel.addEvent(juce::MidiMessage::noteOn(1, 60, (juce::uint8) 100), 0);
    process(wrongChannel);
    const bool rejectsOtherChannel = processor.getActiveNoteCount() == 0 &&
                                      processor.getMidiEventCount() == 0;

    juce::MidiBuffer accepted;
    accepted.addEvent(juce::MidiMessage::noteOn(2, 60, (juce::uint8) 100), 0);
    process(accepted);
    const bool acceptsSelectedChannel = processor.getActiveNoteCount() == 1 &&
                                         processor.getMidiEventCount() == 1;

    juce::MidiBuffer release;
    release.addEvent(juce::MidiMessage::noteOff(2, 60), 37);
    process(release);
    const bool noteOffAccepted = processor.getActiveNoteCount() == 0;

    processor.setMidiChannelFilter(0); // Omni
    juce::MidiBuffer omni;
    omni.addEvent(juce::MidiMessage::noteOn(16, 72, (juce::uint8) 88), 19);
    process(omni);
    const bool omniAcceptsChannel16 = processor.getActiveNoteCount() == 1;

    juce::MidiBuffer allNotesOff;
    allNotesOff.addEvent(juce::MidiMessage::controllerEvent(16, 123, 0), 0);
    process(allNotesOff);
    const bool allNotesOffAccepted = processor.getActiveNoteCount() == 0;

    ok &= rejectsOtherChannel && acceptsSelectedChannel && noteOffAccepted &&
          omniAcceptsChannel16 && allNotesOffAccepted;
    std::printf("[%s] MIDI channel filter / Omni / channel-16 / note-off / CC123\n",
                ok ? "PASS" : "FAIL");
    report << "{\"test\":\"midi_channel_filter\",\"rejects_other_channel\":"
           << (rejectsOtherChannel ? "true" : "false")
           << ",\"accepts_selected_channel\":" << (acceptsSelectedChannel ? "true" : "false")
           << ",\"note_off\":" << (noteOffAccepted ? "true" : "false")
           << ",\"omni_channel16\":" << (omniAcceptsChannel16 ? "true" : "false")
           << ",\"cc123\":" << (allNotesOffAccepted ? "true" : "false")
           << ",\"passed\":" << (ok ? "true" : "false") << "}\n";
    return ok;
}

bool runStandaloneDiagnosticCaptureTest(const juce::File& bankFile,
                                        const juce::File& outputDir,
                                        std::ofstream& report) {
    PianoSSMProcessor processor;
    juce::String error;
    bool ok = processor.loadModelBank(bankFile, error) &&
              processor.selectModel(pssm::ModelSize::L, 44100, 2018, error);
    if (!ok) {
        std::fprintf(stderr, "Diagnostic capture setup failed: %s\n", error.toRawUTF8());
        return false;
    }

    constexpr int blockSize = 2560;
    processor.prepareToPlay(44100.0, blockSize);

    juce::AudioBuffer<float> audio(2, blockSize);
    // Reproduce the real-world case: a note has just been released, but its learned
    // recurrent tail is still present when the user starts diagnostics.
    juce::MidiBuffer primeNoteOn;
    primeNoteOn.addEvent(juce::MidiMessage::noteOn(1, 60, static_cast<juce::uint8>(110)), 0);
    processor.processBlock(audio, primeNoteOn);
    juce::MidiBuffer primeNoteOff;
    primeNoteOff.addEvent(juce::MidiMessage::noteOff(1, 60), 0);
    processor.processBlock(audio, primeNoteOff);

    if (!processor.startDiagnosticTest(error)) {
        std::fprintf(stderr, "Diagnostic capture did not start: %s\n", error.toRawUTF8());
        return false;
    }

    juce::MidiBuffer midi;
    int callbacks = 0;
    while (processor.getDiagnosticStatus() == PianoSSMProcessor::DiagnosticStatus::running &&
           callbacks < 220) {
        midi.clear();
        processor.processBlock(audio, midi);
        ++callbacks;
    }

    const bool captureCompleted =
        processor.getDiagnosticStatus() == PianoSSMProcessor::DiagnosticStatus::completed &&
        processor.getDiagnosticProgressPercent() == 100;
    const auto packageDir = outputDir.getChildFile("standalone_diagnostic_capture_test");
    const bool saved = captureCompleted && processor.saveDiagnosticPackage(packageDir, error);
    const auto wav = packageDir.getChildFile("audio_capture_float32_stereo.wav");
    const auto json = packageDir.getChildFile("diagnostic_report.json");
    const auto csv = packageDir.getChildFile("callback_metrics.csv");
    const auto readme = packageDir.getChildFile("README_KO_EN.txt");
    const bool filesExist = saved && wav.existsAsFile() && wav.getSize() > 44 &&
                            json.existsAsFile() && csv.existsAsFile() && readme.existsAsFile();

    bool resetApplied = false;
    bool internalQpcAvailable = false;
    double idleRmsDbfs = 0.0;
    if (json.existsAsFile()) {
        const auto parsed = juce::JSON::parse(json.loadFileAsString());
        if (auto* object = parsed.getDynamicObject()) {
            resetApplied = object->getProperty("diagnostic_state_reset_applied") == juce::var(true);
            idleRmsDbfs = static_cast<double>(
                object->getProperty("idle_first_2s_left_rms_dbfs"));
            internalQpcAvailable =
                static_cast<int64_t>(object->getProperty("internal_first_callback_qpc")) > 0 &&
                static_cast<int64_t>(object->getProperty("internal_qpc_frequency_hz")) > 0;
        }
    }
    const bool idleBaselineIsQuiet = resetApplied && idleRmsDbfs < -80.0;
    ok = captureCompleted && filesExist && callbacks < 220 && idleBaselineIsQuiet && internalQpcAvailable;
    std::printf("[%s] Standalone diagnostic capture: %d callbacks, %.2f s, "
                "WAV=%s, reset=%s, qpc=%s, idleRms=%.2f dBFS\n",
                ok ? "PASS" : "FAIL", callbacks,
                static_cast<double>(processor.getDiagnosticCapturedFrames()) / 44100.0,
                filesExist ? "saved" : "missing", resetApplied ? "yes" : "no",
                internalQpcAvailable ? "yes" : "no", idleRmsDbfs);
    report << "{\"test\":\"standalone_diagnostic_capture\","
           << "\"completed\":" << (captureCompleted ? "true" : "false")
           << ",\"callbacks\":" << callbacks
           << ",\"captured_frames\":" << static_cast<int64_t>(processor.getDiagnosticCapturedFrames())
           << ",\"wav_saved\":" << (wav.existsAsFile() ? "true" : "false")
           << ",\"json_saved\":" << (json.existsAsFile() ? "true" : "false")
           << ",\"csv_saved\":" << (csv.existsAsFile() ? "true" : "false")
           << ",\"reset_applied\":" << (resetApplied ? "true" : "false")
           << ",\"internal_qpc_available\":" << (internalQpcAvailable ? "true" : "false")
           << ",\"idle_rms_dbfs\":" << idleRmsDbfs
           << ",\"idle_baseline_quiet\":" << (idleBaselineIsQuiet ? "true" : "false")
           << ",\"passed\":" << (ok ? "true" : "false") << "}\n";
    return ok;
}

bool runMidiFileDiagnosticSmokeTest(const juce::File& bankFile,
                                         const juce::File& outputDir,
                                         std::ofstream& report) {
    const auto midiFile = outputDir.getChildFile("diagnostic_midi_fixture.mid");
    midiFile.deleteFile();

    juce::MidiFile sourceMidi;
    sourceMidi.setTicksPerQuarterNote(960);
    juce::MidiMessageSequence track;
    auto addAtTick = [&track](juce::MidiMessage message, double tick) {
        message.setTimeStamp(tick);
        track.addEvent(message);
    };
    addAtTick(juce::MidiMessage::controllerEvent(1, 64, 127), 0.0);
    addAtTick(juce::MidiMessage::noteOn(1, 60, static_cast<juce::uint8>(100)), 0.0);
    addAtTick(juce::MidiMessage::noteOff(1, 60), 240.0);
    addAtTick(juce::MidiMessage::controllerEvent(1, 64, 0), 300.0);
    addAtTick(juce::MidiMessage::noteOn(2, 64, static_cast<juce::uint8>(92)), 480.0);
    addAtTick(juce::MidiMessage::noteOff(2, 64), 720.0);
    sourceMidi.addTrack(track);

    juce::FileOutputStream midiOutput(midiFile);
    if (!midiOutput.openedOk() || !sourceMidi.writeTo(midiOutput)) {
        std::fprintf(stderr, "Could not create the MIDI diagnostic fixture.\n");
        return false;
    }
    midiOutput.flush();

    PianoSSMProcessor processor;
    juce::String error;
    bool ok = processor.loadModelBank(bankFile, error) &&
              processor.selectModel(pssm::ModelSize::S, 44100, 2018, error);
    if (!ok) {
        std::fprintf(stderr, "MIDI diagnostic setup failed: %s\n", error.toRawUTF8());
        return false;
    }

    constexpr int blockSize = 448;
    processor.prepareToPlay(44100.0, blockSize);
    if (!processor.startMidiFileDiagnosticTest(midiFile, error, 1)) {
        std::fprintf(stderr, "MIDI file diagnostic did not start: %s\n", error.toRawUTF8());
        return false;
    }

    juce::AudioBuffer<float> audio(2, blockSize);
    juce::MidiBuffer incomingMidi;
    int callbacks = 0;
    while (processor.getDiagnosticStatus() == PianoSSMProcessor::DiagnosticStatus::running &&
           callbacks < 400) {
        incomingMidi.clear();
        processor.processBlock(audio, incomingMidi);
        ++callbacks;
    }

    const bool completed =
        processor.getDiagnosticStatus() == PianoSSMProcessor::DiagnosticStatus::completed &&
        processor.getDiagnosticProgressPercent() == 100;
    const auto packageDir = outputDir.getChildFile("midi_file_diagnostic_smoke_test");
    const bool saved = completed && processor.saveDiagnosticPackage(packageDir, error);
    const auto wav = packageDir.getChildFile("audio_capture_float32_stereo.wav");
    const auto json = packageDir.getChildFile("diagnostic_report.json");
    const auto schedule = packageDir.getChildFile("midi_event_schedule.csv");
    const auto sourceCopy = packageDir.getChildFile("input_midi_original.mid");

    juce::String mode;
    int midiEventCount = 0;
    int scheduledEvents = 0;
    int playbackSeconds = 0;
    double capturedSeconds = 0.0;
    if (json.existsAsFile()) {
        const auto parsed = juce::JSON::parse(json.loadFileAsString());
        if (auto* object = parsed.getDynamicObject()) {
            mode = object->getProperty("diagnostic_mode").toString();
            midiEventCount = static_cast<int>(object->getProperty("midi_file_channel_event_count"));
            scheduledEvents = static_cast<int>(object->getProperty("midi_events_scheduled"));
            playbackSeconds = static_cast<int>(object->getProperty("midi_playback_duration_seconds"));
            capturedSeconds = static_cast<double>(object->getProperty("recorded_duration_seconds"));
        }
    }

    const bool packageComplete = saved && wav.existsAsFile() && wav.getSize() > 44 &&
                                 json.existsAsFile() && schedule.existsAsFile() &&
                                 sourceCopy.existsAsFile();
    ok = completed && packageComplete && callbacks < 400 &&
         mode == "midi_file_playback" && midiEventCount >= 6 &&
         scheduledEvents >= 6 && playbackSeconds == 1 &&
         capturedSeconds >= 2.99 && processor.getActiveNoteCount() == 0 &&
         processor.getDroppedMidiEventCount() == 0;

    std::printf("[%s] MIDI-file diagnostic smoke: %d callbacks, captured=%.2f s, "
                "sourceEvents=%d scheduled=%d loops=%llu, package=%s\n",
                ok ? "PASS" : "FAIL", callbacks, capturedSeconds, midiEventCount,
                scheduledEvents,
                static_cast<unsigned long long>(processor.getDiagnosticMidiLoopsCompleted()),
                packageComplete ? "saved" : "incomplete");
    report << "{\"test\":\"midi_file_diagnostic_smoke\","
           << "\"completed\":" << (completed ? "true" : "false")
           << ",\"callbacks\":" << callbacks
           << ",\"source_events\":" << midiEventCount
           << ",\"scheduled_events\":" << scheduledEvents
           << ",\"playback_seconds\":" << playbackSeconds
           << ",\"captured_seconds\":" << capturedSeconds
           << ",\"loops_completed\":"
           << processor.getDiagnosticMidiLoopsCompleted()
           << ",\"package_complete\":" << (packageComplete ? "true" : "false")
           << ",\"passed\":" << (ok ? "true" : "false") << "}\n";
    return ok;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: pssm_host_tests <PianoSSM_Bank.pssmb> [output-directory]\n");
        return 2;
    }

    const juce::File bankFile(argv[1]);
    if (!bankFile.existsAsFile()) {
        std::fprintf(stderr, "model bank not found: %s\n", argv[1]);
        return 2;
    }

    const juce::File outputDir = argc >= 3
        ? juce::File(argv[2])
        : juce::File::getCurrentWorkingDirectory().getChildFile("host_diagnostics");
    if (outputDir.createDirectory().failed()) {
        std::fprintf(stderr, "cannot create output directory: %s\n",
                     outputDir.getFullPathName().toRawUTF8());
        return 2;
    }

    const juce::File reportFile = outputDir.getChildFile("host_resampler_report.jsonl");
    std::ofstream report(reportFile.getFullPathName().toStdString(), std::ios::trunc);
    if (!report) {
        std::fprintf(stderr, "cannot write report: %s\n",
                     reportFile.getFullPathName().toRawUTF8());
        return 2;
    }

    bool ok = true;
    for (const int blockSize : {2560, 1537}) {
        ok &= runCase(bankFile, pssm::ModelSize::L, blockSize, outputDir, report);
        ok &= runCase(bankFile, pssm::ModelSize::XL, blockSize, outputDir, report);
    }
    ok &= runFullRange88Tests(bankFile, outputDir, report);
    ok &= runToneQualityTest(report);
    ok &= runMidiChannelFilterTest(bankFile, report);
    ok &= runStandaloneDiagnosticCaptureTest(bankFile, outputDir, report);
    ok &= runMidiFileDiagnosticSmokeTest(bankFile, outputDir, report);

    report.close();
    std::printf("%s: host 44.1 kHz -> 48 kHz processor integration\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
