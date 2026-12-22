#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <commdlg.h>
#include <mmsystem.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>

#include "cpu_features.h"
#include "ssm_model.h"
#include "synth.h"

namespace {

constexpr int kCanvasW = 1440;
constexpr int kCanvasH = 520;
constexpr int kBlockSamples = 512;
constexpr int kAudioBuffers = 4;
constexpr uint32_t kMidiQueueSize = 1024;

constexpr int kKeyFirst = 21;
constexpr int kKeyCount = 88;
constexpr int kKeyTop = 338;
constexpr int kKeyBottom = 500;

const RECT kLoadButton = {300, 296, 424, 322};
const RECT kHeadDownButton = {936, 296, 1014, 322};
const RECT kHeadUpButton = {1022, 296, 1100, 322};
const RECT kSustainButton = {1150, 296, 1250, 322};
const RECT kSoftButton = {1260, 296, 1350, 322};
const RECT kResetButton = {1150, 260, 1350, 286};

COLORREF C(int r, int g, int b) { return RGB(r, g, b); }

struct AudioBuffer {
    WAVEHDR header{};
    std::array<float, kBlockSamples> samples{};
    std::array<int16_t, kBlockSamples * 2> pcm{};
};

struct AudioHost {
    std::unique_ptr<pssm::Model> model;
    std::unique_ptr<pssm::Synth> synth;
    HWAVEOUT device = nullptr;
    HANDLE wakeEvent = nullptr;
    std::thread worker;
    std::atomic<bool> running{false};
    std::atomic<bool> audioError{false};
    std::atomic<int> requestedHead{3};
    std::atomic<float> masterVolume{0.85f};
    std::array<AudioBuffer, kAudioBuffers> buffers{};
    std::array<uint32_t, kMidiQueueSize> midiQueue{};
    std::atomic<uint32_t> queueWrite{0};
    std::atomic<uint32_t> queueRead{0};
    std::wstring modelLabel = L"No model loaded";
    std::wstring status = L"Load a .ssmw model to enable sound";
    bool sustain = false;
    bool soft = false;
};

AudioHost g_audio;
std::array<bool, kKeyCount> g_pressedKeys{};
int g_mouseKey = -1;
bool g_draggingVolume = false;
HFONT g_fontSmall = nullptr;
HFONT g_fontMedium = nullptr;
HFONT g_fontLarge = nullptr;
HFONT g_fontLogo = nullptr;

bool IsWhiteKey(int note) {
    const int pitch = note % 12;
    return pitch == 0 || pitch == 2 || pitch == 4 || pitch == 5 ||
           pitch == 7 || pitch == 9 || pitch == 11;
}

bool IsBlackKey(int note) {
    const int pitch = note % 12;
    return pitch == 1 || pitch == 3 || pitch == 6 || pitch == 8 || pitch == 10;
}

std::wstring Utf8ToWide(const std::string& value) {
    if (value.empty()) return {};
    const int count = MultiByteToWideChar(CP_UTF8, 0, value.c_str(), -1, nullptr, 0);
    if (count <= 1) return std::wstring(value.begin(), value.end());
    std::wstring result(static_cast<size_t>(count), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, value.c_str(), -1, result.data(), count);
    result.pop_back();
    return result;
}

std::string PathToUtf8(const std::filesystem::path& path) {
    const auto value = path.u8string();
    return std::string(value.begin(), value.end());
}

bool QueueMidi(AudioHost& host, uint8_t status, uint8_t data1, uint8_t data2) {
    const uint32_t write = host.queueWrite.load(std::memory_order_relaxed);
    const uint32_t read = host.queueRead.load(std::memory_order_acquire);
    if (write - read >= kMidiQueueSize) return false;
    host.midiQueue[write % kMidiQueueSize] =
        static_cast<uint32_t>(status) |
        (static_cast<uint32_t>(data1) << 8) |
        (static_cast<uint32_t>(data2) << 16);
    host.queueWrite.store(write + 1, std::memory_order_release);
    return true;
}

bool RenderAndSubmit(AudioHost& host, AudioBuffer& buffer) {
    if (!host.running.load(std::memory_order_acquire) || !host.synth || !host.device)
        return false;

    pssm::MidiEvent events[128];
    int eventCount = 0;
    uint32_t read = host.queueRead.load(std::memory_order_relaxed);
    const uint32_t write = host.queueWrite.load(std::memory_order_acquire);
    while (read != write && eventCount < 128) {
        const uint32_t packed = host.midiQueue[read % kMidiQueueSize];
        events[eventCount].sampleOffset = 0;
        events[eventCount].status = static_cast<uint8_t>(packed & 0xffu);
        events[eventCount].data1 = static_cast<uint8_t>((packed >> 8) & 0xffu);
        events[eventCount].data2 = static_cast<uint8_t>((packed >> 16) & 0xffu);
        ++eventCount;
        ++read;
    }
    host.queueRead.store(read, std::memory_order_release);

    host.synth->setHead(host.requestedHead.load(std::memory_order_relaxed));
    host.synth->process(buffer.samples.data(), kBlockSamples, events, eventCount);

    for (int i = 0; i < kBlockSamples; ++i) {
        const float gain = host.masterVolume.load(std::memory_order_relaxed);
        const float sample = std::clamp(buffer.samples[static_cast<size_t>(i)] * gain, -1.0f, 1.0f);
        const int16_t pcm = static_cast<int16_t>(sample * 32767.0f);
        buffer.pcm[static_cast<size_t>(i) * 2] = pcm;
        buffer.pcm[static_cast<size_t>(i) * 2 + 1] = pcm;
    }

    const MMRESULT result = waveOutWrite(host.device, &buffer.header, sizeof(WAVEHDR));
    if (result != MMSYSERR_NOERROR) {
        host.audioError.store(true, std::memory_order_release);
        return false;
    }
    return true;
}

void AudioWorker(AudioHost* host) {
    while (host->running.load(std::memory_order_acquire)) {
        WaitForSingleObject(host->wakeEvent, 100);
        if (!host->running.load(std::memory_order_acquire)) break;

        for (auto& buffer : host->buffers) {
            if (!host->running.load(std::memory_order_acquire)) break;
            if ((buffer.header.dwFlags & WHDR_DONE) != 0)
                RenderAndSubmit(*host, buffer);
        }
    }
}

void StopAudio(AudioHost& host) {
    host.running.store(false, std::memory_order_release);
    if (host.wakeEvent) SetEvent(host.wakeEvent);
    if (host.worker.joinable()) host.worker.join();

    if (host.device) {
        waveOutReset(host.device);
        for (auto& buffer : host.buffers) {
            if ((buffer.header.dwFlags & WHDR_PREPARED) != 0)
                waveOutUnprepareHeader(host.device, &buffer.header, sizeof(WAVEHDR));
        }
        waveOutClose(host.device);
        host.device = nullptr;
    }
    if (host.wakeEvent) {
        CloseHandle(host.wakeEvent);
        host.wakeEvent = nullptr;
    }
}

bool StartAudio(AudioHost& host) {
    if (!host.model || !host.synth) return false;
    StopAudio(host);
    host.audioError.store(false, std::memory_order_release);

    WAVEFORMATEX format{};
    format.wFormatTag = WAVE_FORMAT_PCM;
    format.nChannels = 2;
    format.nSamplesPerSec = static_cast<DWORD>(host.model->sampleRate);
    format.wBitsPerSample = 16;
    format.nBlockAlign = static_cast<WORD>(format.nChannels * format.wBitsPerSample / 8);
    format.nAvgBytesPerSec = format.nSamplesPerSec * format.nBlockAlign;

    host.wakeEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!host.wakeEvent) {
        host.status = L"Could not create the audio event";
        return false;
    }

    MMRESULT result = waveOutOpen(&host.device, WAVE_MAPPER, &format,
                                  reinterpret_cast<DWORD_PTR>(host.wakeEvent), 0, CALLBACK_EVENT);
    if (result != MMSYSERR_NOERROR) {
        host.status = L"No compatible Windows audio output device";
        CloseHandle(host.wakeEvent);
        host.wakeEvent = nullptr;
        host.device = nullptr;
        return false;
    }

    for (auto& buffer : host.buffers) {
        buffer.header = {};
        buffer.header.lpData = reinterpret_cast<LPSTR>(buffer.pcm.data());
        buffer.header.dwBufferLength = static_cast<DWORD>(buffer.pcm.size() * sizeof(int16_t));
        result = waveOutPrepareHeader(host.device, &buffer.header, sizeof(WAVEHDR));
        if (result != MMSYSERR_NOERROR) {
            host.status = L"Could not prepare the audio buffer";
            StopAudio(host);
            return false;
        }
    }

    host.queueRead.store(0, std::memory_order_release);
    host.queueWrite.store(0, std::memory_order_release);
    host.running.store(true, std::memory_order_release);
    for (auto& buffer : host.buffers) {
        if (!RenderAndSubmit(host, buffer)) {
            host.status = L"Audio stream could not be started";
            StopAudio(host);
            return false;
        }
    }

    host.worker = std::thread(AudioWorker, &host);
    host.status = L"Audio engine running";
    return true;
}

bool LoadModelFile(const std::filesystem::path& path) {
    auto model = std::make_unique<pssm::Model>();
    std::string error;
    if (!pssm::Model::load(PathToUtf8(path), *model, error)) {
        g_audio.status = L"Model load failed: " + Utf8ToWide(error);
        return false;
    }

    auto synth = std::make_unique<pssm::Synth>();
    const pssm::Kernel kernel = pssm::cpuFeatures().usable()
        ? pssm::Kernel::AVX2FMA3 : pssm::Kernel::Scalar;
    if (!synth->prepare(model.get(), kernel)) {
        g_audio.status = L"Could not initialise the Piano-SSM engine";
        return false;
    }

    StopAudio(g_audio);
    g_audio.model = std::move(model);
    g_audio.synth = std::move(synth);
    const int initialHead = std::min(3, g_audio.model->nHeads - 1);
    g_audio.requestedHead.store(initialHead, std::memory_order_release);
    g_audio.modelLabel = Utf8ToWide(g_audio.model->name);
    g_audio.status = std::wstring(L"Loaded with ") +
        Utf8ToWide(pssm::kernelName(kernel)) + L" kernel";

    if (!StartAudio(g_audio))
        g_audio.status = L"Model loaded; audio output is unavailable";
    return true;
}

bool OpenModelDialog(HWND window) {
    wchar_t filename[MAX_PATH] = {};
    OPENFILENAMEW dialog{};
    dialog.lStructSize = sizeof(dialog);
    dialog.hwndOwner = window;
    dialog.lpstrFilter = L"Piano-SSM model (*.ssmw)\0*.ssmw\0All files (*.*)\0*.*\0";
    dialog.lpstrFile = filename;
    dialog.nMaxFile = MAX_PATH;
    dialog.lpstrTitle = L"Load Piano-SSM model";
    dialog.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_HIDEREADONLY;
    if (!GetOpenFileNameW(&dialog)) return false;
    return LoadModelFile(std::filesystem::path(filename));
}

void TryLoadDefaultModel() {
    const std::array<std::filesystem::path, 2> folders = {
        std::filesystem::path(L"models"),
        std::filesystem::path(L"build/models")
    };
    for (const auto& folder : folders) {
        std::error_code ec;
        if (!std::filesystem::exists(folder, ec)) continue;
        for (std::filesystem::directory_iterator it(folder, ec), end; !ec && it != end; it.increment(ec)) {
            if (it->is_regular_file(ec) && it->path().extension() == L".ssmw") {
                if (LoadModelFile(it->path())) return;
            }
        }
    }
}

RECT MakeRect(int left, int top, int right, int bottom) {
    return RECT{left, top, right, bottom};
}

void Fill(HDC dc, const RECT& rect, COLORREF color) {
    HBRUSH brush = CreateSolidBrush(color);
    FillRect(dc, &rect, brush);
    DeleteObject(brush);
}

void Label(HDC dc, int x, int y, int w, int h, const std::wstring& value,
           COLORREF color, HFONT font, UINT alignment = DT_LEFT | DT_VCENTER | DT_SINGLELINE) {
    RECT rect = MakeRect(x, y, x + w, y + h);
    SetBkMode(dc, TRANSPARENT);
    SetTextColor(dc, color);
    HGDIOBJ oldFont = SelectObject(dc, font);
    DrawTextW(dc, value.c_str(), -1, &rect, alignment);
    SelectObject(dc, oldFont);
}

void Panel(HDC dc, const RECT& rect, COLORREF fill, COLORREF border, int radius = 9) {
    HBRUSH brush = CreateSolidBrush(fill);
    HPEN pen = CreatePen(PS_SOLID, 1, border);
    HGDIOBJ oldBrush = SelectObject(dc, brush);
    HGDIOBJ oldPen = SelectObject(dc, pen);
    RoundRect(dc, rect.left, rect.top, rect.right, rect.bottom, radius, radius);
    SelectObject(dc, oldBrush);
    SelectObject(dc, oldPen);
    DeleteObject(brush);
    DeleteObject(pen);
}

void Button(HDC dc, const RECT& rect, const std::wstring& text, bool active = false,
            bool accent = false) {
    const COLORREF face = accent ? C(10, 88, 146) :
        (active ? C(22, 112, 164) : C(47, 51, 56));
    Panel(dc, rect, face, active || accent ? C(44, 162, 235) : C(91, 96, 102), 5);
    Label(dc, rect.left + 2, rect.top + 1, rect.right - rect.left - 4,
          rect.bottom - rect.top - 2, text, C(235, 239, 242), g_fontSmall,
          DT_CENTER | DT_VCENTER | DT_SINGLELINE);
}

void Knob(HDC dc, int cx, int cy, int radius, const std::wstring& name,
          bool blueRing = false, double position = 0.25) {
    const COLORREF ring = blueRing ? C(0, 145, 255) : C(112, 119, 126);
    HBRUSH outer = CreateSolidBrush(C(30, 33, 37));
    HPEN outerPen = CreatePen(PS_SOLID, blueRing ? 4 : 2, ring);
    HGDIOBJ oldBrush = SelectObject(dc, outer);
    HGDIOBJ oldPen = SelectObject(dc, outerPen);
    Ellipse(dc, cx - radius, cy - radius, cx + radius, cy + radius);
    SelectObject(dc, oldBrush);
    SelectObject(dc, oldPen);
    DeleteObject(outer);
    DeleteObject(outerPen);

    HBRUSH inner = CreateSolidBrush(C(54, 59, 64));
    HPEN innerPen = CreatePen(PS_SOLID, 1, C(18, 20, 23));
    oldBrush = SelectObject(dc, inner);
    oldPen = SelectObject(dc, innerPen);
    Ellipse(dc, cx - radius + 5, cy - radius + 5, cx + radius - 5, cy + radius - 5);
    SelectObject(dc, oldBrush);
    SelectObject(dc, oldPen);
    DeleteObject(inner);
    DeleteObject(innerPen);

    const double angle = (-135.0 + 270.0 * position) * 3.14159265358979323846 / 180.0;
    const int x2 = cx + static_cast<int>(std::cos(angle) * (radius - 8));
    const int y2 = cy + static_cast<int>(std::sin(angle) * (radius - 8));
    HPEN pointer = CreatePen(PS_SOLID, 2, C(230, 235, 239));
    oldPen = SelectObject(dc, pointer);
    MoveToEx(dc, cx, cy, nullptr);
    LineTo(dc, x2, y2);
    SelectObject(dc, oldPen);
    DeleteObject(pointer);
    Label(dc, cx - 39, cy + radius + 5, 78, 17, name, C(175, 181, 187), g_fontSmall, DT_CENTER | DT_VCENTER);
}

void Wheel(HDC dc, int x, const std::wstring& name, int thumbY) {
    Panel(dc, MakeRect(x, 102, x + 20, 246), C(17, 19, 22), C(6, 7, 8), 5);
    Fill(dc, MakeRect(x + 5, 110, x + 15, 238), C(49, 53, 58));
    Panel(dc, MakeRect(x + 1, thumbY, x + 19, thumbY + 20), C(92, 98, 104), C(145, 151, 158), 3);
    Label(dc, x - 14, 250, 48, 16, name, C(180, 185, 190), g_fontSmall, DT_CENTER | DT_VCENTER);
}

void DrawScreen(HDC dc) {
    const RECT screen = MakeRect(560, 63, 900, 250);
    Panel(dc, screen, C(7, 10, 14), C(84, 94, 103), 8);
    Fill(dc, MakeRect(570, 73, 890, 239), C(20, 32, 43));
    Fill(dc, MakeRect(570, 73, 890, 97), C(38, 71, 93));
    Label(dc, 580, 75, 290, 19, L"NGRAND  /  PERFORMANCE", C(222, 237, 246), g_fontMedium);
    Label(dc, 580, 103, 292, 21, L"PIANO-SSM  |  NEURAL PIANO ENGINE", C(98, 198, 245), g_fontSmall);

    const std::wstring model = g_audio.modelLabel.size() > 31
        ? g_audio.modelLabel.substr(0, 28) + L"..." : g_audio.modelLabel;
    Label(dc, 580, 128, 300, 22, L"MODEL  " + model, C(244, 245, 237), g_fontMedium);
    const int maxHeads = g_audio.model ? g_audio.model->nHeads : 0;
    const int head = g_audio.requestedHead.load(std::memory_order_relaxed);
    const std::wstring headLabel = maxHeads > 0
        ? L"OUTPUT HEAD  " + std::to_wstring(head + 1) + L" / " + std::to_wstring(maxHeads)
        : L"OUTPUT HEAD  --";
    Label(dc, 580, 154, 300, 20, headLabel, C(100, 208, 255), g_fontMedium);

    const int active = static_cast<int>(std::count(g_pressedKeys.begin(), g_pressedKeys.end(), true));
    Label(dc, 580, 179, 300, 19,
          L"MIDI INPUT  " + std::to_wstring(active) + L" ACTIVE KEYS",
          C(214, 224, 232), g_fontSmall);
    Label(dc, 580, 203, 300, 22, g_audio.status, C(177, 194, 207), g_fontSmall);
    Fill(dc, MakeRect(580, 229, 880, 231), C(47, 90, 117));
}

void DrawKeyboard(HDC dc) {
    constexpr int left = 35;
    constexpr int right = 1405;
    const double whiteWidth = static_cast<double>(right - left) / 52.0;
    const int whiteTop = kKeyTop;
    const int whiteBottom = kKeyBottom;
    const int blackBottom = kKeyTop + 93;

    int whiteIndex = 0;
    for (int note = kKeyFirst; note < kKeyFirst + kKeyCount; ++note) {
        if (!IsWhiteKey(note)) continue;
        const int x1 = left + static_cast<int>(std::round(whiteIndex * whiteWidth));
        const int x2 = left + static_cast<int>(std::round((whiteIndex + 1) * whiteWidth));
        const bool pressed = g_pressedKeys[static_cast<size_t>(note - kKeyFirst)];
        const RECT key = MakeRect(x1, whiteTop, x2, whiteBottom);
        Fill(dc, key, pressed ? C(162, 218, 245) : C(237, 238, 235));
        HPEN pen = CreatePen(PS_SOLID, 1, C(49, 52, 55));
        HGDIOBJ oldPen = SelectObject(dc, pen);
        HGDIOBJ oldBrush = SelectObject(dc, GetStockObject(NULL_BRUSH));
        Rectangle(dc, x1, whiteTop, x2, whiteBottom);
        SelectObject(dc, oldBrush);
        SelectObject(dc, oldPen);
        DeleteObject(pen);
        ++whiteIndex;
    }

    whiteIndex = 0;
    for (int note = kKeyFirst; note < kKeyFirst + kKeyCount; ++note) {
        if (IsWhiteKey(note)) {
            ++whiteIndex;
            continue;
        }
        if (!IsBlackKey(note)) continue;
        const int center = left + static_cast<int>(std::round(whiteIndex * whiteWidth));
        const int half = 8;
        const bool pressed = g_pressedKeys[static_cast<size_t>(note - kKeyFirst)];
        const RECT key = MakeRect(center - half, whiteTop, center + half, blackBottom);
        Panel(dc, key, pressed ? C(16, 115, 177) : C(22, 24, 27),
              pressed ? C(79, 191, 247) : C(7, 8, 10), 3);
        Fill(dc, MakeRect(center - half + 3, whiteTop + 4, center + half - 3, whiteTop + 9),
             pressed ? C(83, 190, 243) : C(65, 70, 75));
    }
}

int HitKeyboard(int x, int y) {
    if (y < kKeyTop || y >= kKeyBottom) return -1;
    constexpr int left = 35;
    constexpr int right = 1405;
    const double whiteWidth = static_cast<double>(right - left) / 52.0;
    const int blackBottom = kKeyTop + 93;

    int whiteIndex = 0;
    if (y < blackBottom) {
        for (int note = kKeyFirst; note < kKeyFirst + kKeyCount; ++note) {
            if (IsWhiteKey(note)) {
                ++whiteIndex;
                continue;
            }
            if (!IsBlackKey(note)) continue;
            const int center = left + static_cast<int>(std::round(whiteIndex * whiteWidth));
            if (x >= center - 8 && x < center + 8) return note;
        }
    }

    whiteIndex = 0;
    for (int note = kKeyFirst; note < kKeyFirst + kKeyCount; ++note) {
        if (!IsWhiteKey(note)) continue;
        const int x1 = left + static_cast<int>(std::round(whiteIndex * whiteWidth));
        const int x2 = left + static_cast<int>(std::round((whiteIndex + 1) * whiteWidth));
        if (x >= x1 && x < x2) return note;
        ++whiteIndex;
    }
    return -1;
}

bool InRect(int x, int y, const RECT& rect) {
    return x >= rect.left && x < rect.right && y >= rect.top && y < rect.bottom;
}

void DrawWorkstation(HDC dc, int clientWidth, int clientHeight) {
    SetMapMode(dc, MM_ANISOTROPIC);
    SetWindowExtEx(dc, kCanvasW, kCanvasH, nullptr);
    SetViewportExtEx(dc, clientWidth, clientHeight, nullptr);

    Fill(dc, MakeRect(0, 0, kCanvasW, kCanvasH), C(30, 32, 35));
    Panel(dc, MakeRect(8, 8, 1432, 512), C(22, 24, 27), C(7, 8, 10), 22);
    Panel(dc, MakeRect(18, 18, 1422, 330), C(28, 30, 33), C(52, 56, 60), 12);
    Fill(dc, MakeRect(22, 22, 1418, 55), C(19, 21, 24));

    Label(dc, 45, 23, 155, 26, L"NGRAND", C(235, 239, 242), g_fontLogo);
    Label(dc, 203, 25, 245, 23, L"PERFORMANCE WORKSTATION", C(131, 139, 146), g_fontSmall);
    const float master = std::max(0.001f, g_audio.masterVolume.load(std::memory_order_relaxed));
    const int masterDb = static_cast<int>(std::round(20.0f * std::log10(master)));
    Label(dc, 1240, 26, 145, 20, L"MASTER  " + std::to_wstring(masterDb) + L" dB", C(177, 185, 191), g_fontSmall, DT_RIGHT | DT_VCENTER);

    Wheel(dc, 65, L"PITCH", 178);
    Wheel(dc, 105, L"MOD", 143);
    Button(dc, MakeRect(54, 282, 116, 308), L"RESET", false, false);
    Button(dc, MakeRect(122, 282, 184, 308), L"ASSIGN", false, false);

    Knob(dc, 270, 150, 21, L"VOLUME", false, g_audio.masterVolume.load(std::memory_order_relaxed));
    Knob(dc, 334, 150, 21, L"BRIGHT", false, 0.42);
    Knob(dc, 405, 150, 21, L"ATTACK", false, 0.30);
    Knob(dc, 476, 150, 21, L"RELEASE", false, 0.54);
    Knob(dc, 505, 244, 14, L"FX SEND", false, 0.36);

    for (int i = 0; i < 8; ++i) {
        const int x = 250 + i * 39;
        const bool lit = (i == 0 || i == 3);
        Fill(dc, MakeRect(x - 5, 215, x + 5, 224), lit ? C(255, 91, 43) : C(70, 75, 81));
        Panel(dc, MakeRect(x - 10, 234, x + 10, 263), C(39, 43, 48), C(12, 14, 16), 3);
    }

    DrawScreen(dc);

    Knob(dc, 945, 151, 29, L"DATA", true, 0.63);
    Button(dc, MakeRect(1010, 88, 1090, 116), L"PERFORM", true);
    Button(dc, MakeRect(1010, 123, 1090, 151), L"PART");
    Button(dc, MakeRect(1010, 158, 1090, 186), L"MOTION");
    Button(dc, MakeRect(1010, 193, 1090, 221), L"SCENE");
    Button(dc, MakeRect(1010, 228, 1090, 256), L"UTILITY");

    Button(dc, MakeRect(1120, 86, 1190, 112), L"HOME");
    Button(dc, MakeRect(1200, 86, 1270, 112), L"EDIT");
    Button(dc, MakeRect(1280, 86, 1350, 112), L"STORE");
    Button(dc, MakeRect(1120, 125, 1190, 151), L"ARP");
    Button(dc, MakeRect(1200, 125, 1270, 151), L"SEQ");
    Button(dc, MakeRect(1280, 125, 1350, 151), L"SCENE");
    Button(dc, MakeRect(1120, 164, 1190, 190), L"PART 1");
    Button(dc, MakeRect(1200, 164, 1270, 190), L"PART 2");
    Button(dc, MakeRect(1280, 164, 1350, 190), L"PART 3");
    Button(dc, MakeRect(1120, 203, 1190, 229), L"SHIFT");
    Button(dc, MakeRect(1200, 203, 1270, 229), L"EXIT");
    Button(dc, MakeRect(1280, 203, 1350, 229), L"ENTER");

    Button(dc, kLoadButton, L"LOAD MODEL", false, true);
    Button(dc, kHeadDownButton, L"HEAD  -");
    Button(dc, kHeadUpButton, L"HEAD  +");
    Button(dc, kSustainButton, g_audio.sustain ? L"SUSTAIN ON" : L"SUSTAIN", g_audio.sustain);
    Button(dc, kSoftButton, g_audio.soft ? L"SOFT ON" : L"SOFT", g_audio.soft);
    Button(dc, kResetButton, L"MIDI RESET");

    Label(dc, 1370, 76, 28, 32, L"N", C(0, 137, 239), g_fontMedium, DT_CENTER | DT_VCENTER);
    Label(dc, 1370, 110, 28, 32, L"G", C(0, 137, 239), g_fontMedium, DT_CENTER | DT_VCENTER);
    Label(dc, 1370, 144, 28, 32, L"R", C(0, 137, 239), g_fontMedium, DT_CENTER | DT_VCENTER);
    Label(dc, 1370, 178, 28, 32, L"A", C(0, 137, 239), g_fontMedium, DT_CENTER | DT_VCENTER);
    Label(dc, 1370, 212, 28, 32, L"N", C(0, 137, 239), g_fontMedium, DT_CENTER | DT_VCENTER);
    Label(dc, 1370, 246, 28, 32, L"D", C(0, 137, 239), g_fontMedium, DT_CENTER | DT_VCENTER);

    Panel(dc, MakeRect(18, 332, 1422, 506), C(15, 17, 19), C(8, 9, 10), 5);
    DrawKeyboard(dc);
}

void CreateFonts() {
    g_fontSmall = CreateFontW(-11, 0, 0, 0, FW_MEDIUM, FALSE, FALSE, FALSE,
                              DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                              CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_DONTCARE, L"Segoe UI");
    g_fontMedium = CreateFontW(-14, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE,
                               DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                               CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_DONTCARE, L"Segoe UI");
    g_fontLarge = CreateFontW(-19, 0, 0, 0, FW_BOLD, FALSE, FALSE, FALSE,
                              DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                              CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_DONTCARE, L"Segoe UI");
    g_fontLogo = CreateFontW(-23, 0, 0, 0, FW_BOLD, FALSE, FALSE, FALSE,
                             DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                             CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_DONTCARE, L"Segoe UI");
}

void DeleteFonts() {
    if (g_fontSmall) DeleteObject(g_fontSmall);
    if (g_fontMedium) DeleteObject(g_fontMedium);
    if (g_fontLarge) DeleteObject(g_fontLarge);
    if (g_fontLogo) DeleteObject(g_fontLogo);
}

void ReleaseMouseKey() {
    if (g_mouseKey >= 0 && g_mouseKey < 128) {
        QueueMidi(g_audio, 0x80, static_cast<uint8_t>(g_mouseKey), 0);
        if (g_mouseKey >= kKeyFirst && g_mouseKey < kKeyFirst + kKeyCount)
            g_pressedKeys[static_cast<size_t>(g_mouseKey - kKeyFirst)] = false;
        g_mouseKey = -1;
    }
}

LRESULT CALLBACK WindowProc(HWND window, UINT message, WPARAM wParam, LPARAM lParam) {
    switch (message) {
    case WM_CREATE:
        CreateFonts();
        SetTimer(window, 1, 33, nullptr);
        TryLoadDefaultModel();
        return 0;

    case WM_TIMER:
        InvalidateRect(window, nullptr, FALSE);
        return 0;

    case WM_LBUTTONDOWN: {
        RECT client{};
        GetClientRect(window, &client);
        const int x = static_cast<int>(LOWORD(lParam)) * kCanvasW / std::max(1L, client.right);
        const int y = static_cast<int>(HIWORD(lParam)) * kCanvasH / std::max(1L, client.bottom);

        const int dx = x - 270;
        const int dy = y - 150;
        if (dx * dx + dy * dy <= 21 * 21) {
            g_draggingVolume = true;
            const float value = std::clamp((185.0f - static_cast<float>(y)) / 70.0f, 0.0f, 1.0f);
            g_audio.masterVolume.store(value, std::memory_order_release);
            SetCapture(window);
            InvalidateRect(window, nullptr, FALSE);
            return 0;
        }

        const int note = HitKeyboard(x, y);
        if (note >= 0) {
            ReleaseMouseKey();
            g_mouseKey = note;
            g_pressedKeys[static_cast<size_t>(note - kKeyFirst)] = true;
            QueueMidi(g_audio, 0x90, static_cast<uint8_t>(note), 104);
            SetCapture(window);
            InvalidateRect(window, nullptr, FALSE);
            return 0;
        }

        if (InRect(x, y, kLoadButton)) {
            OpenModelDialog(window);
        } else if (InRect(x, y, kHeadDownButton) && g_audio.model) {
            const int current = g_audio.requestedHead.load(std::memory_order_relaxed);
            g_audio.requestedHead.store(std::max(0, current - 1), std::memory_order_release);
        } else if (InRect(x, y, kHeadUpButton) && g_audio.model) {
            const int current = g_audio.requestedHead.load(std::memory_order_relaxed);
            g_audio.requestedHead.store(std::min(g_audio.model->nHeads - 1, current + 1), std::memory_order_release);
        } else if (InRect(x, y, kSustainButton)) {
            g_audio.sustain = !g_audio.sustain;
            QueueMidi(g_audio, 0xB0, 64, g_audio.sustain ? 127 : 0);
        } else if (InRect(x, y, kSoftButton)) {
            g_audio.soft = !g_audio.soft;
            QueueMidi(g_audio, 0xB0, 67, g_audio.soft ? 127 : 0);
        } else if (InRect(x, y, kResetButton)) {
            QueueMidi(g_audio, 0xB0, 123, 0);
            QueueMidi(g_audio, 0xB0, 64, 0);
            QueueMidi(g_audio, 0xB0, 66, 0);
            QueueMidi(g_audio, 0xB0, 67, 0);
            g_audio.sustain = false;
            g_audio.soft = false;
            g_pressedKeys.fill(false);
            ReleaseMouseKey();
        } else if (x >= 54 && x <= 116 && y >= 282 && y <= 308) {
            QueueMidi(g_audio, 0xB0, 123, 0);
            g_pressedKeys.fill(false);
        }
        InvalidateRect(window, nullptr, FALSE);
        return 0;
    }

    case WM_MOUSEMOVE:
        if (g_draggingVolume) {
            RECT client{};
            GetClientRect(window, &client);
            const int y = static_cast<int>(HIWORD(lParam)) * kCanvasH / std::max(1L, client.bottom);
            const float value = std::clamp((185.0f - static_cast<float>(y)) / 70.0f, 0.0f, 1.0f);
            g_audio.masterVolume.store(value, std::memory_order_release);
            InvalidateRect(window, nullptr, FALSE);
            return 0;
        }
        break;

    case WM_LBUTTONUP:
        g_draggingVolume = false;
        ReleaseMouseKey();
        ReleaseCapture();
        InvalidateRect(window, nullptr, FALSE);
        return 0;

    case WM_CAPTURECHANGED:
        g_draggingVolume = false;
        ReleaseMouseKey();
        return 0;

    case WM_KEYDOWN:
        if (wParam == VK_LEFT && g_audio.model) {
            const int current = g_audio.requestedHead.load(std::memory_order_relaxed);
            g_audio.requestedHead.store(std::max(0, current - 1), std::memory_order_release);
            InvalidateRect(window, nullptr, FALSE);
            return 0;
        }
        if (wParam == VK_RIGHT && g_audio.model) {
            const int current = g_audio.requestedHead.load(std::memory_order_relaxed);
            g_audio.requestedHead.store(std::min(g_audio.model->nHeads - 1, current + 1), std::memory_order_release);
            InvalidateRect(window, nullptr, FALSE);
            return 0;
        }
        break;

    case WM_PAINT: {
        PAINTSTRUCT ps{};
        HDC windowDc = BeginPaint(window, &ps);
        RECT client{};
        GetClientRect(window, &client);
        const int width = std::max(1L, client.right);
        const int height = std::max(1L, client.bottom);
        HDC memoryDc = CreateCompatibleDC(windowDc);
        HBITMAP bitmap = CreateCompatibleBitmap(windowDc, width, height);
        HGDIOBJ oldBitmap = SelectObject(memoryDc, bitmap);
        DrawWorkstation(memoryDc, width, height);
        BitBlt(windowDc, 0, 0, width, height, memoryDc, 0, 0, SRCCOPY);
        SelectObject(memoryDc, oldBitmap);
        DeleteObject(bitmap);
        DeleteDC(memoryDc);
        EndPaint(window, &ps);
        return 0;
    }

    case WM_DESTROY:
        KillTimer(window, 1);
        ReleaseMouseKey();
        StopAudio(g_audio);
        DeleteFonts();
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(window, message, wParam, lParam);
}

} // namespace

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR, int showCommand) {
    SetProcessDPIAware();

    const wchar_t className[] = L"NGrandWorkstationWindow";
    WNDCLASSW windowClass{};
    windowClass.lpfnWndProc = WindowProc;
    windowClass.hInstance = instance;
    windowClass.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    windowClass.hbrBackground = reinterpret_cast<HBRUSH>(COLOR_WINDOW + 1);
    windowClass.lpszClassName = className;

    if (!RegisterClassW(&windowClass)) return 1;

    HWND window = CreateWindowExW(
        0, className, L"NGRAND - Performance Workstation",
        WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN,
        CW_USEDEFAULT, CW_USEDEFAULT, 1460, 570,
        nullptr, nullptr, instance, nullptr);
    if (!window) return 1;

    ShowWindow(window, showCommand);
    UpdateWindow(window);

    MSG message{};
    while (GetMessageW(&message, nullptr, 0, 0) > 0) {
        TranslateMessage(&message);
        DispatchMessageW(&message);
    }
    return static_cast<int>(message.wParam);
}
