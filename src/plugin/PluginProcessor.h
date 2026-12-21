#pragma once

#include <juce_audio_utils/juce_audio_utils.h>

#include "model_bank.h"
#include "synth.h"
#include "WindowsLoopbackCapture.h"

#include <array>
#include <atomic>
#include <vector>

class PianoSSMProcessor final : public juce::AudioProcessor {
public:
    enum class DiagnosticStatus : int { idle = 0, running, completed, cancelled, failed };
    struct DiagnosticCallbackRecord {
        uint64_t elapsedNs = 0;
        uint64_t synthNs = 0;
        uint64_t resamplerNs = 0;
        uint64_t midiEvents = 0;
        uint32_t blockSamples = 0;
        uint32_t channels = 0;
    };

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
    void setMidiChannelFilter(int channel) noexcept;
    int getMidiChannelFilter() const noexcept { return midiChannelFilter_.load(std::memory_order_relaxed); }

    void setMasterGain(float linearGain) noexcept;
    float getMasterGain() const noexcept { return masterGain_.load(std::memory_order_relaxed); }
    float getAutoGainLinear() const noexcept { return autoGainLinear_.load(std::memory_order_relaxed); }
    void requestMidiReset() noexcept { midiResetPending_.store(true, std::memory_order_release); }

    // Lock-free telemetry snapshots for the editor's LCD. These are written by the audio thread.
    int getActiveNoteCount() const noexcept { return activeNoteCount_.load(std::memory_order_relaxed); }
    uint32_t getLastMidiEvent() const noexcept { return lastMidiEvent_.load(std::memory_order_relaxed); }
    uint64_t getMidiEventCount() const noexcept { return midiEventCount_.load(std::memory_order_relaxed); }
    uint64_t getDroppedMidiEventCount() const noexcept { return droppedMidiEvents_.load(std::memory_order_relaxed); }
    float getOutputPeak() const noexcept { return outputPeak_.load(std::memory_order_relaxed); }
    float getRealtimeLoadPercent() const noexcept { return realtimeLoadPercent_.load(std::memory_order_relaxed); }
    uint64_t getRealtimeLateCount() const noexcept { return realtimeLateCount_.load(std::memory_order_relaxed); }
    uint64_t getResamplerResetCount() const noexcept { return resamplerResetCount_.load(std::memory_order_relaxed); }
    int getHostSampleRate() const noexcept { return hostSampleRateDisplay_.load(std::memory_order_relaxed); }

    // Standalone-only automated capture. MIDI parsing, allocation and file I/O are
    // completed off the audio thread. Short files loop; longer files are truncated.
    bool startDiagnosticTest(juce::String& error);
    bool startMidiFileDiagnosticTest(const juce::File& midiFile, juce::String& error,
                                     int playbackSeconds = 60);
    bool isMidiFileDiagnosticMode() const noexcept {
        return diagnosticMidiMode_.load(std::memory_order_acquire);
    }
    uint64_t getDiagnosticMidiScheduledEvents() const noexcept {
        return diagnosticMidiScheduledEvents_.load(std::memory_order_relaxed);
    }
    uint64_t getDiagnosticMidiLoopsCompleted() const noexcept {
        return diagnosticMidiLoopsCompleted_.load(std::memory_order_relaxed);
    }
    void cancelDiagnosticTest() noexcept;
    DiagnosticStatus getDiagnosticStatus() const noexcept {
        return diagnosticStatus_.load(std::memory_order_acquire);
    }
    int getDiagnosticProgressPercent() const noexcept;
    size_t getDiagnosticCapturedFrames() const noexcept {
        return diagnosticCapturedFrames_.load(std::memory_order_acquire);
    }
    bool saveDiagnosticPackage(const juce::File& runDirectory, juce::String& error);

private:
    struct RuntimeSlot {
        pssm::Model model;
        pssm::Synth synth;
        juce::WindowedSincInterpolator resampler;
        double resamplePosition = 1.0;
        float outputCalibrationGain = 1.0f;
        std::atomic<unsigned> readers{0};
    };

    static constexpr int kRuntimeSlots = 3;
    static constexpr int kMaxHostBlock = 16384;
    static constexpr int kMaxMidiEvents = 4096;
    struct QueuedMidiEvent {
        int sampleOffset = 0;
        uint32_t order = 0;
        uint8_t status = 0, data1 = 0, data2 = 0;
    };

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
    std::array<QueuedMidiEvent, kMaxMidiEvents> queuedMidiEvents_{};

    std::atomic<float> masterGain_{1.0f};
    std::atomic<float> autoGainLinear_{1.0f};
    std::atomic<bool> midiResetPending_{false};
    std::atomic<int> midiChannelFilter_{0}; // 0 = Omni; 1..16 = one-based MIDI channel
    std::atomic<int> hostSampleRateDisplay_{44100};
    std::atomic<int> activeNoteCount_{0};
    std::atomic<uint32_t> lastMidiEvent_{0}; // status:data1:data2 in bits 16..0
    std::atomic<uint64_t> midiEventCount_{0};
    std::atomic<uint64_t> droppedMidiEvents_{0};
    std::atomic<float> outputPeak_{0.0f};
    std::atomic<float> realtimeLoadPercent_{0.0f};
    std::atomic<uint64_t> realtimeLateCount_{0};
    std::atomic<uint64_t> resamplerResetCount_{0};

    struct DiagnosticMidiEvent {
        uint64_t sampleFrame = 0; // event offset within one loop at the active host rate
        uint8_t status = 0, data1 = 0, data2 = 0;
    };
    static constexpr size_t kDiagnosticMaxMidiEvents = 250000;
    static constexpr size_t kDiagnosticMaxCallbacks = 65536;
    bool startDiagnosticCapture(size_t durationSeconds, juce::String& error);
    std::vector<DiagnosticMidiEvent> diagnosticMidiEvents_; // immutable during capture
    juce::File diagnosticMidiSourceFile_;
    double diagnosticMidiFileDurationSeconds_ = 0.0;
    double diagnosticMidiLoopDurationSeconds_ = 0.0;
    uint64_t diagnosticMidiLoopDurationFrames_ = 0;
    uint64_t diagnosticMidiPlaybackFrames_ = 0;
    uint64_t diagnosticMidiNoteOnCount_ = 0;
    int diagnosticMidiFileType_ = -1;
    int diagnosticMidiPlaybackSeconds_ = 0;
    std::atomic<bool> diagnosticMidiMode_{false};
    std::atomic<uint64_t> diagnosticMidiScheduledEvents_{0};
    std::atomic<uint64_t> diagnosticMidiLoopsCompleted_{0};
    size_t diagnosticMidiEventIndex_ = 0; // audio thread only
    uint64_t diagnosticMidiLoopIndex_ = 0; // audio thread only
    bool diagnosticMidiAllSoundsOffSent_ = false; // audio thread only
    std::vector<float> diagnosticAudio_; // interleaved stereo float32; allocated before capture
    std::vector<DiagnosticCallbackRecord> diagnosticRecords_;
    std::atomic<bool> diagnosticCaptureActive_{false};
    std::atomic<unsigned> diagnosticAudioUsers_{0};
    std::atomic<DiagnosticStatus> diagnosticStatus_{DiagnosticStatus::idle};
    std::atomic<size_t> diagnosticCapturedFrames_{0};
    std::atomic<size_t> diagnosticTargetFrames_{0};
    std::atomic<size_t> diagnosticCallbackRecordCount_{0};
    std::atomic<int> diagnosticSampleRate_{44100};
    std::atomic<bool> diagnosticResetPending_{false};
    std::atomic<bool> diagnosticStateResetDone_{false};
    std::atomic<uint64_t> diagnosticFirstCallbackQpc_{0};
    std::atomic<uint64_t> diagnosticQpcFrequency_{0};
    WindowsLoopbackCapture loopbackCapture_;
    uint64_t diagnosticHostFramePosition_ = 0; // audio thread only while capture is active
    size_t diagnosticCueIndex_ = 0;            // audio thread only while capture is active

    // Audio-thread-only state. Gain follows the UI target with a 10 ms exponential ramp.
    float currentGain_ = 1.0f;
    float gainSmoothingCoeff_ = 0.01f;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(PianoSSMProcessor)
};
