#include "WindowsLoopbackCapture.h"

#if JUCE_WINDOWS
 #ifndef NOMINMAX
  #define NOMINMAX
 #endif
 #include <windows.h>
 #include <mmdeviceapi.h>
 #include <audioclient.h>
 #include <audiopolicy.h>
 #include <mmreg.h>
 #include <ksmedia.h>
 #include <wrl/client.h>
 #include <objbase.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>

#if JUCE_WINDOWS
namespace {
using Microsoft::WRL::ComPtr;

juce::String hresultText(const char* operation, HRESULT hr) {
    return juce::String(operation) + " failed (HRESULT 0x" +
           juce::String::toHexString(static_cast<int64_t>(static_cast<uint32_t>(hr))) + ")";
}

bool getFormatInfo(const WAVEFORMATEX* format, bool& isFloat, int& bits) {
    if (format == nullptr || format->nChannels == 0 || format->nSamplesPerSec == 0 ||
        format->nBlockAlign == 0)
        return false;

    WORD tag = format->wFormatTag;
    if (tag == WAVE_FORMAT_EXTENSIBLE &&
        format->cbSize >= sizeof(WAVEFORMATEXTENSIBLE) - sizeof(WAVEFORMATEX)) {
        const auto* extended = reinterpret_cast<const WAVEFORMATEXTENSIBLE*>(format);
        if (IsEqualGUID(extended->SubFormat, KSDATAFORMAT_SUBTYPE_IEEE_FLOAT))
            tag = WAVE_FORMAT_IEEE_FLOAT;
        else if (IsEqualGUID(extended->SubFormat, KSDATAFORMAT_SUBTYPE_PCM))
            tag = WAVE_FORMAT_PCM;
        else
            return false;
        // Decode using the container width. Valid bits may be smaller (for example
        // 24 meaningful bits stored in a 32-bit PCM container).
        bits = static_cast<int>(format->wBitsPerSample);
    } else {
        bits = static_cast<int>(format->wBitsPerSample);
    }

    isFloat = tag == WAVE_FORMAT_IEEE_FLOAT;
    if (!isFloat && tag != WAVE_FORMAT_PCM)
        return false;
    if (isFloat && bits != 32 && bits != 64)
        return false;
    if (!isFloat && bits != 8 && bits != 16 && bits != 24 && bits != 32)
        return false;
    return true;
}

float decodeSample(const BYTE* source, bool isFloat, int bits) noexcept {
    if (isFloat) {
        if (bits == 32) {
            float value = 0.0f;
            std::memcpy(&value, source, sizeof(value));
            return std::isfinite(value) ? value : 0.0f;
        }
        double value = 0.0;
        std::memcpy(&value, source, sizeof(value));
        return std::isfinite(value) ? static_cast<float>(value) : 0.0f;
    }

    switch (bits) {
        case 8:
            return (static_cast<float>(*source) - 128.0f) / 128.0f;
        case 16: {
            int16_t value = 0;
            std::memcpy(&value, source, sizeof(value));
            return static_cast<float>(value) / 32768.0f;
        }
        case 24: {
            int32_t value = static_cast<int32_t>(source[0]) |
                            (static_cast<int32_t>(source[1]) << 8) |
                            (static_cast<int32_t>(source[2]) << 16);
            if ((value & 0x00800000) != 0)
                value |= static_cast<int32_t>(0xff000000);
            return static_cast<float>(value) / 8388608.0f;
        }
        case 32: {
            int32_t value = 0;
            std::memcpy(&value, source, sizeof(value));
            return static_cast<float>(static_cast<double>(value) / 2147483648.0);
        }
        default:
            return 0.0f;
    }
}
} // namespace
#endif

WindowsLoopbackCapture::~WindowsLoopbackCapture() {
    stop();
}

bool WindowsLoopbackCapture::start(int maximumDurationSeconds, juce::String& error) {
    stop();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        samples_.clear();
        error_.clear();
        endpointId_.clear();
    }
    stopRequested_.store(false, std::memory_order_release);
    started_.store(false, std::memory_order_relaxed);
    finished_.store(false, std::memory_order_relaxed);
    sampleRate_.store(0, std::memory_order_relaxed);
    sourceChannels_.store(0, std::memory_order_relaxed);
    capturedFrames_.store(0, std::memory_order_relaxed);
    discontinuities_.store(0, std::memory_order_relaxed);
    timestampErrors_.store(0, std::memory_order_relaxed);
    startQpc_.store(0, std::memory_order_relaxed);
    qpcFrequency_.store(0, std::memory_order_relaxed);
    firstPacketQpc100ns_.store(0, std::memory_order_relaxed);
    firstPacketDiscontinuity_.store(false, std::memory_order_relaxed);
    firstDiscontinuityRecorded_.store(false, std::memory_order_relaxed);
    firstDiscontinuityFrame_.store(0, std::memory_order_relaxed);
    firstDiscontinuityQpc100ns_.store(0, std::memory_order_relaxed);
    attempted_.store(true, std::memory_order_release);

#if JUCE_WINDOWS
    try {
        worker_ = std::thread(&WindowsLoopbackCapture::run, this,
                              juce::jlimit(1, 60, maximumDurationSeconds));
    } catch (const std::exception& exception) {
        error = "Could not start WASAPI loopback worker: " + juce::String(exception.what());
        setError(error);
        finished_.store(true, std::memory_order_release);
        return false;
    }
    error.clear();
    return true;
#else
    error = "WASAPI loopback is only available on Windows.";
    setError(error);
    finished_.store(true, std::memory_order_release);
    return false;
#endif
}

bool WindowsLoopbackCapture::waitUntilStarted(int timeoutMs) noexcept {
    const auto deadline = std::chrono::steady_clock::now() +
        std::chrono::milliseconds(std::max(0, timeoutMs));
    while (!started_.load(std::memory_order_acquire) &&
           !finished_.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return started_.load(std::memory_order_acquire);
}

void WindowsLoopbackCapture::stop() noexcept {
    stopRequested_.store(true, std::memory_order_release);
    if (worker_.joinable())
        worker_.join();
}

void WindowsLoopbackCapture::setError(const juce::String& message) noexcept {
    try {
        std::lock_guard<std::mutex> lock(mutex_);
        error_ = message;
    } catch (...) {
    }
}

WindowsLoopbackCapture::Snapshot WindowsLoopbackCapture::getSnapshot() const {
    Snapshot result;
    result.attempted = attempted_.load(std::memory_order_acquire);
    result.started = started_.load(std::memory_order_acquire);
    result.finished = finished_.load(std::memory_order_acquire);
    result.sampleRate = sampleRate_.load(std::memory_order_relaxed);
    result.sourceChannels = sourceChannels_.load(std::memory_order_relaxed);
    result.capturedFrames = capturedFrames_.load(std::memory_order_relaxed);
    result.discontinuities = discontinuities_.load(std::memory_order_relaxed);
    result.timestampErrors = timestampErrors_.load(std::memory_order_relaxed);
    result.startQpc = startQpc_.load(std::memory_order_relaxed);
    result.qpcFrequency = qpcFrequency_.load(std::memory_order_relaxed);
    result.firstPacketQpc100ns = firstPacketQpc100ns_.load(std::memory_order_relaxed);
    result.firstPacketDiscontinuity =
        firstPacketDiscontinuity_.load(std::memory_order_relaxed);
    result.firstDiscontinuityAvailable =
        firstDiscontinuityRecorded_.load(std::memory_order_acquire);
    result.firstDiscontinuityFrame =
        firstDiscontinuityFrame_.load(std::memory_order_relaxed);
    result.firstDiscontinuityQpc100ns =
        firstDiscontinuityQpc100ns_.load(std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        result.endpointId = endpointId_;
        result.error = error_;
    }
    return result;
}

bool WindowsLoopbackCapture::copyCapturedStereo(std::vector<float>& destination,
                                                int& sampleRate,
                                                juce::String& error) const {
    if (!finished_.load(std::memory_order_acquire)) {
        error = "WASAPI loopback capture has not stopped yet.";
        return false;
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        destination = samples_;
        error = error_;
    }
    sampleRate = sampleRate_.load(std::memory_order_relaxed);
    if (destination.size() < 2u || sampleRate <= 0) {
        if (error.isEmpty())
            error = "WASAPI loopback produced no audio frames.";
        return false;
    }
    return true;
}

void WindowsLoopbackCapture::run(int maximumDurationSeconds) noexcept {
#if JUCE_WINDOWS
    HRESULT comResult = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    const bool uninitializeCom = SUCCEEDED(comResult);
    if (FAILED(comResult) && comResult != RPC_E_CHANGED_MODE) {
        setError(hresultText("CoInitializeEx", comResult));
        finished_.store(true, std::memory_order_release);
        return;
    }

    HANDLE eventHandle = nullptr;
    WAVEFORMATEX* mixFormat = nullptr;
    ComPtr<IMMDeviceEnumerator> enumerator;
    ComPtr<IMMDevice> endpoint;
    ComPtr<IAudioClient> audioClient;
    ComPtr<IAudioCaptureClient> captureClient;
    auto cleanup = [&] {
        if (audioClient)
            audioClient->Stop();
        if (eventHandle != nullptr)
            CloseHandle(eventHandle);
        if (mixFormat != nullptr)
            CoTaskMemFree(mixFormat);
        if (uninitializeCom)
            CoUninitialize();
        finished_.store(true, std::memory_order_release);
    };

    HRESULT hr = CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL,
                                  IID_PPV_ARGS(&enumerator));
    if (FAILED(hr)) {
        setError(hresultText("Create MMDeviceEnumerator", hr));
        cleanup();
        return;
    }
    hr = enumerator->GetDefaultAudioEndpoint(eRender, eConsole, &endpoint);
    if (FAILED(hr)) {
        setError(hresultText("Get default render endpoint", hr));
        cleanup();
        return;
    }

    LPWSTR endpointId = nullptr;
    if (SUCCEEDED(endpoint->GetId(&endpointId)) && endpointId != nullptr) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            endpointId_ = juce::String(endpointId);
        }
        CoTaskMemFree(endpointId);
    }

    hr = endpoint->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr,
                            reinterpret_cast<void**>(audioClient.GetAddressOf()));
    if (FAILED(hr)) {
        setError(hresultText("Activate IAudioClient", hr));
        cleanup();
        return;
    }
    hr = audioClient->GetMixFormat(&mixFormat);
    if (FAILED(hr) || mixFormat == nullptr) {
        setError(hresultText("GetMixFormat", hr));
        cleanup();
        return;
    }

    bool isFloat = false;
    int bits = 0;
    if (!getFormatInfo(mixFormat, isFloat, bits)) {
        setError("The Windows shared render format is not a supported PCM/IEEE-float format.");
        cleanup();
        return;
    }

    const int channels = static_cast<int>(mixFormat->nChannels);
    const int rate = static_cast<int>(mixFormat->nSamplesPerSec);
    const int bytesPerSample = static_cast<int>(mixFormat->wBitsPerSample / 8);
    if (channels <= 0 || channels > 32 || bytesPerSample <= 0 ||
        mixFormat->nBlockAlign < channels * bytesPerSample) {
        setError("The Windows shared render format has invalid channel or block alignment.");
        cleanup();
        return;
    }

    sampleRate_.store(rate, std::memory_order_relaxed);
    sourceChannels_.store(channels, std::memory_order_relaxed);
    const REFERENCE_TIME bufferDuration = 10000000; // one second, shared-mode loopback
    const DWORD flags = AUDCLNT_STREAMFLAGS_LOOPBACK | AUDCLNT_STREAMFLAGS_EVENTCALLBACK;
    hr = audioClient->Initialize(AUDCLNT_SHAREMODE_SHARED, flags,
                                 bufferDuration, 0, mixFormat, nullptr);
    if (FAILED(hr)) {
        setError(hresultText("Initialize WASAPI shared loopback (exclusive mode is unsupported)", hr));
        cleanup();
        return;
    }

    eventHandle = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (eventHandle == nullptr) {
        setError("CreateEvent failed for the WASAPI loopback stream.");
        cleanup();
        return;
    }
    hr = audioClient->SetEventHandle(eventHandle);
    if (FAILED(hr)) {
        setError(hresultText("SetEventHandle", hr));
        cleanup();
        return;
    }
    hr = audioClient->GetService(IID_PPV_ARGS(&captureClient));
    if (FAILED(hr)) {
        setError(hresultText("Get IAudioCaptureClient", hr));
        cleanup();
        return;
    }
    hr = audioClient->Start();
    if (FAILED(hr)) {
        setError(hresultText("Start WASAPI loopback", hr));
        cleanup();
        return;
    }

    LARGE_INTEGER qpc{};
    LARGE_INTEGER qpcFrequency{};
    QueryPerformanceCounter(&qpc);
    QueryPerformanceFrequency(&qpcFrequency);
    startQpc_.store(static_cast<uint64_t>(qpc.QuadPart), std::memory_order_relaxed);
    qpcFrequency_.store(static_cast<uint64_t>(qpcFrequency.QuadPart),
                        std::memory_order_relaxed);
    started_.store(true, std::memory_order_release);

    const uint64_t frameLimit = static_cast<uint64_t>(rate) *
                                static_cast<uint64_t>(maximumDurationSeconds + 2);
    bool firstPacketSeen = false;
    bool keepRunning = true;
    while (keepRunning && !stopRequested_.load(std::memory_order_acquire) &&
           capturedFrames_.load(std::memory_order_relaxed) < frameLimit) {
        const DWORD waitResult = WaitForSingleObject(eventHandle, 100);
        if (waitResult == WAIT_FAILED) {
            setError("WaitForSingleObject failed while capturing WASAPI loopback.");
            break;
        }

        UINT32 packetFrames = 0;
        hr = captureClient->GetNextPacketSize(&packetFrames);
        if (FAILED(hr)) {
            setError(hresultText("GetNextPacketSize", hr));
            break;
        }

        while (packetFrames != 0) {
            BYTE* data = nullptr;
            UINT32 frames = 0;
            DWORD bufferFlags = 0;
            UINT64 devicePosition = 0, qpcPosition = 0;
            hr = captureClient->GetBuffer(&data, &frames, &bufferFlags,
                                          &devicePosition, &qpcPosition);
            if (FAILED(hr)) {
                setError(hresultText("IAudioCaptureClient::GetBuffer", hr));
                keepRunning = false;
                break;
            }

            const bool packetHasDiscontinuity =
                (bufferFlags & AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY) != 0;
            if (!firstPacketSeen) {
                // WASAPI may flag the first packet because capture starts in the
                // middle of an already-running render stream. This is a stream-start
                // condition, not a gap inside the samples recorded by this capture.
                firstPacketSeen = true;
                firstPacketDiscontinuity_.store(packetHasDiscontinuity,
                                                std::memory_order_relaxed);
            } else if (packetHasDiscontinuity) {
                discontinuities_.fetch_add(1, std::memory_order_relaxed);
                bool expectedNoDiscontinuity = false;
                if (firstDiscontinuityRecorded_.compare_exchange_strong(
                        expectedNoDiscontinuity, true, std::memory_order_acq_rel)) {
                    firstDiscontinuityFrame_.store(
                        capturedFrames_.load(std::memory_order_relaxed),
                        std::memory_order_relaxed);
                    firstDiscontinuityQpc100ns_.store(qpcPosition,
                                                      std::memory_order_relaxed);
                }
            }
            if ((bufferFlags & AUDCLNT_BUFFERFLAGS_TIMESTAMP_ERROR) != 0)
                timestampErrors_.fetch_add(1, std::memory_order_relaxed);
            uint64_t expected = 0;
            firstPacketQpc100ns_.compare_exchange_strong(expected, qpcPosition,
                                                         std::memory_order_relaxed);

            const uint64_t alreadyCaptured = capturedFrames_.load(std::memory_order_relaxed);
            const uint64_t remaining = frameLimit > alreadyCaptured ? frameLimit - alreadyCaptured : 0;
            const UINT32 framesToCopy = static_cast<UINT32>(
                std::min<uint64_t>(frames, remaining));
            if (framesToCopy > 0) {
                std::vector<float> packet(static_cast<size_t>(framesToCopy) * 2u, 0.0f);
                if ((bufferFlags & AUDCLNT_BUFFERFLAGS_SILENT) == 0 && data != nullptr) {
                    for (UINT32 frame = 0; frame < framesToCopy; ++frame) {
                        const BYTE* frameData = data + static_cast<size_t>(frame) * mixFormat->nBlockAlign;
                        const float left = decodeSample(frameData, isFloat, bits);
                        float right = left;
                        if (channels > 1)
                            right = decodeSample(frameData + bytesPerSample, isFloat, bits);
                        packet[static_cast<size_t>(frame) * 2u] = left;
                        packet[static_cast<size_t>(frame) * 2u + 1u] = right;
                    }
                }
                try {
                    std::lock_guard<std::mutex> lock(mutex_);
                    samples_.insert(samples_.end(), packet.begin(), packet.end());
                } catch (...) {
                    setError("Out of memory while collecting the WASAPI loopback stream.");
                    keepRunning = false;
                }
                capturedFrames_.fetch_add(framesToCopy, std::memory_order_relaxed);
            }

            const HRESULT releaseResult = captureClient->ReleaseBuffer(frames);
            if (FAILED(releaseResult)) {
                setError(hresultText("IAudioCaptureClient::ReleaseBuffer", releaseResult));
                keepRunning = false;
                break;
            }

            hr = captureClient->GetNextPacketSize(&packetFrames);
            if (FAILED(hr)) {
                setError(hresultText("GetNextPacketSize", hr));
                keepRunning = false;
                break;
            }
        }
    }

    cleanup();
#else
    juce::ignoreUnused(maximumDurationSeconds);
    setError("WASAPI loopback is only available on Windows.");
    finished_.store(true, std::memory_order_release);
#endif
}
