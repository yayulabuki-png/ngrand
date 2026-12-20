#pragma once

#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_audio_basics/utilities/juce_Interpolators.h>

#include "model_bank.h"
#include "synth.h"

#include <array>
#include <atomic>
#include <vector>

class PianoSSMProcessor final : public juce::AudioProcessor {
public:
    PianoSSMProcessor();
    ~PianoSSMProcessor() override = default;

    const juce::String getName() const override;
    bool acceptsMidi() const override { return true; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 8.0; }

    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}

    void prepareToPlay(double sampleRate, int samplesPerBlockExpected) override;
    void releaseResources() override;
    bool isBusesLayoutSupported(const BusesLayout& layouts) const override;
    void processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midiMessages) override;
    using AudioProcessor::processBlock;

    bool hasEditor() const override { return true; }
    juce::AudioProcessorEditor* createEditor() override;

    void getStateInformation(juce::MemoryBlock& destData) override;
    void setStateInformation(const void* data, int sizeInBytes) override;

    bool loadModelBank(const juce::File& file, juce::String& error);
    bool selectModel(pssm::ModelSize size, int sampleRate, uint32_t year, juce::String& error);
    std::vector<pssm::ModelChoice> getModelChoices() const;
    juce::String getBankPath() const;
    bool isModelReady() const noexcept { return activeSlot_.load(std::memory_order_acquire) >= 0; }

    pssm::ModelSize getSelectedSize() const noexcept;
    int getSelectedSampleRate() const noexcept { return selectedSampleRate_.load(std::memory_order_relaxed); }
    uint32_t getSelectedYear() const noexcept { return selectedYear_.load(std::memory_order_relaxed); }

    void setVirtualNote(int note, uint8_t velocity) noexcept;

private:
    struct RuntimeSlot {
        pssm::Model model;
        pssm::Synth synth;
        juce::LagrangeInterpolator resampler;
        double resamplePosition = 1.0;
        std::atomic<unsigned> readers{0};
    };

    static constexpr int kRuntimeSlots = 3;
    static constexpr int kMaxHostBlock = 16384;
    static constexpr int kMaxMidiEvents = 4096;

    int acquireActiveSlot() noexcept;
    void releaseActiveSlot(int index) noexcept;
    void tryLoadDefaultBank();

    pssm::ModelBank bank_;                   // accessed only from the message/state thread
    juce::File bankFile_;
    juce::CriticalSection stateLock_;

    std::array<RuntimeSlot, kRuntimeSlots> slots_;
    std::atomic<int> activeSlot_{-1};
    std::atomic<int> selectedSize_{static_cast<int>(pssm::ModelSize::L)};
    std::atomic<int> selectedSampleRate_{44100};
    std::atomic<uint32_t> selectedYear_{2018};

    std::array<std::atomic<uint8_t>, 128> virtualNotes_{};
    uint8_t previousVirtualNotes_[128]{};
    int lastAudioSlot_ = -1;

    double hostSampleRate_ = 44100.0;
    int maxBlockSize_ = 512;
    std::vector<float> sourceScratch_;
    std::array<int, kMaxHostBlock> hostToSource_{};
    std::array<pssm::MidiEvent, kMaxMidiEvents> eventScratch_{};

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(PianoSSMProcessor)
};
