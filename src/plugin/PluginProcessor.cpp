#include "PluginProcessor.h"
#include "PluginEditor.h"

#include "cpu_features.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <string>
#include <utility>

#if JUCE_WINDOWS
 #ifndef NOMINMAX
  #define NOMINMAX
 #endif
 #include <windows.h>
#endif

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter();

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

struct RealtimeMeter {
    RealtimeMeter(std::atomic<float>& loadValue,
                  std::atomic<uint64_t>& lateCount,
                  double rate,
                  int blockSamples) noexcept
        : load(loadValue), late(lateCount), sampleRate(rate), samples(blockSamples),
          start(std::chrono::steady_clock::now()) {}

    ~RealtimeMeter() noexcept {
        if (samples <= 0 || sampleRate <= 0.0) {
            load.store(0.0f, std::memory_order_relaxed);
            return;
        }
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        const double budget = static_cast<double>(samples) / sampleRate;
        load.store(static_cast<float>(100.0 * elapsed / budget), std::memory_order_relaxed);
        // This measures callback time exceeding one block period, not a hardware/driver xrun counter.
        if (elapsed > budget) late.fetch_add(1, std::memory_order_relaxed);
    }

    std::atomic<float>& load;
    std::atomic<uint64_t>& late;
    double sampleRate;
    int samples;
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
    masterGain_.store(juce::jlimit(0.0f, 1.9952623f, linearGain), std::memory_order_relaxed);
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
    const int totalSamples = buffer.getNumSamples();
    const int channels = buffer.getNumChannels();
    RealtimeMeter meter(realtimeLoadPercent_, realtimeLateCount_, hostSampleRate_, totalSamples);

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
        auto addEvent = [&](int sourceOffset, uint8_t status, uint8_t data1, uint8_t data2) {
            if (eventCount >= kMaxMidiEvents) {
                droppedMidiEvents_.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            queuedMidiEvents_[static_cast<size_t>(eventCount++)] =
                {sourceOffset, eventOrder++, status, data1, data2};
            lastMidiEvent_.store((static_cast<uint32_t>(status) << 16) |
                                 (static_cast<uint32_t>(data1) << 8) |
                                  static_cast<uint32_t>(data2), std::memory_order_relaxed);
            midiEventCount_.fetch_add(1, std::memory_order_relaxed);
        };

        const int channelFilter = midiChannelFilter_.load(std::memory_order_relaxed);
        for (const auto metadata : midiMessages) {
            const int hostOffset = metadata.samplePosition;
            if (hostOffset < blockStart || hostOffset >= blockStart + blockSamples) continue;

            const auto& message = metadata.getMessage();
            const auto* raw = message.getRawData();
            const int rawBytes = message.getRawDataSize();
            if (raw == nullptr || rawBytes <= 0 || (raw[0] & 0x80u) == 0) continue;

            const uint8_t status = raw[0];
            // This instrument consumes MIDI 1.0 channel-voice messages. System common,
            // SysEx and real-time messages are not part of the 88-key model input.
            if (status >= 0xf0) continue;
            const int messageChannel = static_cast<int>(status & 0x0fu) + 1;
            if (channelFilter != 0 && messageChannel != channelFilter) continue;

            const uint8_t data1 = rawBytes > 1 ? static_cast<uint8_t>(raw[1] & 0x7fu) : 0;
            const uint8_t data2 = rawBytes > 2 ? static_cast<uint8_t>(raw[2] & 0x7fu) : 0;
            const int localOffset = hostOffset - blockStart;
            addEvent(hostToSource_[static_cast<size_t>(localOffset)], status, data1, data2);
        }

        // The virtual keyboard shares the selected MIDI channel (Ch 1 in Omni mode).
        // Adding these transitions after host events gives deterministic ordering when
        // a physical controller and the on-screen keyboard touch the same key/sample.
        if (blockStart == 0) {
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

        // Merge physical and virtual events by engine-sample offset. The sequence number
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

        slot.synth.process(sourceScratch_.data(), sourceSamples, eventScratch_.data(), eventCount);
        if (ratio == 1.0 && sourceSamples == blockSamples) {
            // Matched rates need no interpolation. Bypassing the resampler preserves the
            // model samples exactly and removes an unnecessary stateful filter from this path.
            std::copy_n(sourceScratch_.data(), blockSamples, output + blockStart);
            slot.resamplePosition = position;
        } else {
            const int consumed = slot.resampler.process(ratio, sourceScratch_.data(),
                                                        output + blockStart, blockSamples);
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
