#pragma once

#include <juce_core/juce_core.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// Captures the Windows shared render endpoint with WASAPI loopback on a worker
// thread. It never runs on the instrument's real-time audio callback.
class WindowsLoopbackCapture final {
public:
    struct Snapshot {
        bool attempted = false;
        bool started = false;
        bool finished = false;
        int sampleRate = 0;
        int sourceChannels = 0;
        uint64_t capturedFrames = 0;
        uint64_t discontinuities = 0;
        uint64_t timestampErrors = 0;
        uint64_t startQpc = 0;
        uint64_t qpcFrequency = 0;
        uint64_t firstPacketQpc100ns = 0;
        bool firstPacketDiscontinuity = false;
        bool firstDiscontinuityAvailable = false;
        uint64_t firstDiscontinuityFrame = 0;
        uint64_t firstDiscontinuityQpc100ns = 0;
        juce::String endpointId;
        juce::String error;
    };

    WindowsLoopbackCapture() = default;
    ~WindowsLoopbackCapture();

    WindowsLoopbackCapture(const WindowsLoopbackCapture&) = delete;
    WindowsLoopbackCapture& operator=(const WindowsLoopbackCapture&) = delete;

    bool start(int maximumDurationSeconds, juce::String& error);
    // Called on the message thread so the internal WAV does not start before
    // the WASAPI worker has actually started its render-endpoint stream.
    bool waitUntilStarted(int timeoutMs) noexcept;
    void stop() noexcept;
    Snapshot getSnapshot() const;
    bool copyCapturedStereo(std::vector<float>& destination, int& sampleRate,
                            juce::String& error) const;

private:
    void run(int maximumDurationSeconds) noexcept;
    void setError(const juce::String& message) noexcept;

    mutable std::mutex mutex_;
    std::vector<float> samples_;
    juce::String error_;
    juce::String endpointId_;
    std::thread worker_;
    std::atomic<bool> stopRequested_{false};
    std::atomic<bool> started_{false};
    std::atomic<bool> finished_{false};
    std::atomic<int> sampleRate_{0};
    std::atomic<int> sourceChannels_{0};
    std::atomic<uint64_t> capturedFrames_{0};
    std::atomic<uint64_t> discontinuities_{0};
    std::atomic<uint64_t> timestampErrors_{0};
    std::atomic<uint64_t> startQpc_{0};
    std::atomic<uint64_t> qpcFrequency_{0};
    std::atomic<uint64_t> firstPacketQpc100ns_{0};
    std::atomic<bool> firstPacketDiscontinuity_{false};
    std::atomic<bool> firstDiscontinuityRecorded_{false};
    std::atomic<uint64_t> firstDiscontinuityFrame_{0};
    std::atomic<uint64_t> firstDiscontinuityQpc100ns_{0};
    std::atomic<bool> attempted_{false};
};
