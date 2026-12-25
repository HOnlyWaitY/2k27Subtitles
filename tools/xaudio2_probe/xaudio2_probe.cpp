/*
 * NBA 2K27 Offline XAudio2.9 Voice Probe (Read-Only Diagnostic Proxy)
 *
 * Strictly for local offline single-player diagnostics (EAC disabled).
 * Does NOT modify game memory, audio samples, or playback behavior.
 *
 * Purpose:
 *   Determine whether NBA 2K27 submits commentary to XAudio2.9 via dedicated
 *   IXAudio2SourceVoice / IXAudio2SubmixVoice channels (clean commentary dry
 *   stem) or pre-mixes all audio into a single master stream before XAudio2.
 *
 * Outputs (in game root directory, next to NBA2K27.exe):
 *   - xaudio2_probe.log       : Voice graph, formats, volume changes, summary
 *   - xaudio2_probe_wavs\*.wav: Short 8s PCM samples from active voices during
 *                               gameplay (captured at t>=60s and t>=120s)
 */

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif

#include <windows.h>
#include <mmreg.h>
#include <ksmedia.h>
#include <xaudio2.h>

#include <atomic>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cwchar>

namespace {

// ---------------------------------------------------------------------------
// Globals & Synchronization
// ---------------------------------------------------------------------------

HMODULE g_selfModule = nullptr;
HMODULE g_origModule = nullptr;
INIT_ONCE g_initOnce = INIT_ONCE_STATIC_INIT;

CRITICAL_SECTION g_lock;
bool g_lockReady = false;

wchar_t g_gameRoot[MAX_PATH] = {};
wchar_t g_logPath[MAX_PATH] = {};
wchar_t g_wavDir[MAX_PATH] = {};

FILE* g_logFile = nullptr;
ULONGLONG g_startTick = 0;

std::atomic<bool> g_stopReporter{false};
HANDLE g_reporterThread = nullptr;

// Original exported functions from xaudio2_9redist_orig.dll
using PfnXAudio2Create = HRESULT(WINAPI*)(IXAudio2**, UINT32, XAUDIO2_PROCESSOR);
using PfnXAudio2CreateWithVersionInfo = HRESULT(WINAPI*)(IXAudio2**, UINT32, XAUDIO2_PROCESSOR, DWORD);
using PfnCreateAudioReverb = HRESULT(WINAPI*)(IUnknown**);
using PfnCreateAudioVolumeMeter = HRESULT(WINAPI*)(IUnknown**);
using PfnCreateFX = HRESULT(WINAPI*)(REFCLSID, IUnknown**, const void*, UINT32);
using PfnX3DAudioCalculate = void(WINAPI*)(const BYTE*, const void*, const void*, UINT32, void*);
using PfnX3DAudioInitialize = HRESULT(WINAPI*)(UINT32, float, BYTE*);

PfnXAudio2Create g_origXAudio2Create = nullptr;
PfnXAudio2CreateWithVersionInfo g_origXAudio2CreateWithVersionInfo = nullptr;
PfnCreateAudioReverb g_origCreateAudioReverb = nullptr;
PfnCreateAudioVolumeMeter g_origCreateAudioVolumeMeter = nullptr;
PfnCreateFX g_origCreateFX = nullptr;
PfnX3DAudioCalculate g_origX3DAudioCalculate = nullptr;
PfnX3DAudioInitialize g_origX3DAudioInitialize = nullptr;

// Vtable method typedefs (exact XAudio 2.9 ABI)
using PfnCreateSourceVoice = HRESULT(STDMETHODCALLTYPE*)(
    IXAudio2*, IXAudio2SourceVoice**, const WAVEFORMATEX*, UINT32, float,
    IXAudio2VoiceCallback*, const XAUDIO2_VOICE_SENDS*, const XAUDIO2_EFFECT_CHAIN*);
using PfnCreateSubmixVoice = HRESULT(STDMETHODCALLTYPE*)(
    IXAudio2*, IXAudio2SubmixVoice**, UINT32, UINT32, UINT32, UINT32,
    const XAUDIO2_VOICE_SENDS*, const XAUDIO2_EFFECT_CHAIN*);
using PfnCreateMasteringVoice = HRESULT(STDMETHODCALLTYPE*)(
    IXAudio2*, IXAudio2MasteringVoice**, UINT32, UINT32, UINT32, LPCWSTR,
    const XAUDIO2_EFFECT_CHAIN*, AUDIO_STREAM_CATEGORY);

using PfnSetOutputVoices = HRESULT(STDMETHODCALLTYPE*)(IXAudio2Voice*, const XAUDIO2_VOICE_SENDS*);
using PfnSetVolume = HRESULT(STDMETHODCALLTYPE*)(IXAudio2Voice*, float, UINT32);
using PfnDestroyVoice = void(STDMETHODCALLTYPE*)(IXAudio2Voice*);
using PfnSubmitSourceBuffer = HRESULT(STDMETHODCALLTYPE*)(
    IXAudio2SourceVoice*, const XAUDIO2_BUFFER*, const XAUDIO2_BUFFER_WMA*);

// Per-vtable original function storage (handles multiple vtable instances safely)
struct VtblEntry {
    void** vtbl;
    void* orig;
};

constexpr int kMaxVtbls = 16;

struct HookSlot {
    VtblEntry entries[kMaxVtbls];
    int count = 0;

    void* find(void** vtbl) const {
        for (int i = 0; i < count; ++i) {
            if (entries[i].vtbl == vtbl) return entries[i].orig;
        }
        return count > 0 ? entries[0].orig : nullptr;
    }

    bool install(void** vtbl, int slotIndex, void* hookFn) {
        if (!vtbl) return false;
        for (int i = 0; i < count; ++i) {
            if (entries[i].vtbl == vtbl) return true;
        }
        if (vtbl[slotIndex] == hookFn) return true;
        if (count >= kMaxVtbls) return false;

        DWORD oldProt = 0;
        if (!VirtualProtect(&vtbl[slotIndex], sizeof(void*), PAGE_READWRITE, &oldProt)) {
            return false;
        }
        void* orig = InterlockedExchangePointer(&vtbl[slotIndex], hookFn);
        DWORD dummy = 0;
        VirtualProtect(&vtbl[slotIndex], sizeof(void*), oldProt, &dummy);

        entries[count].vtbl = vtbl;
        entries[count].orig = orig;
        ++count;
        return true;
    }
};

HookSlot g_hkCreateSourceVoice;
HookSlot g_hkCreateSubmixVoice;
HookSlot g_hkCreateMasteringVoice;

HookSlot g_hkSrcSetOutputVoices;
HookSlot g_hkSrcSetVolume;
HookSlot g_hkSrcDestroyVoice;
HookSlot g_hkSrcSubmitSourceBuffer;

HookSlot g_hkSubSetOutputVoices;
HookSlot g_hkSubSetVolume;
HookSlot g_hkSubDestroyVoice;

// ---------------------------------------------------------------------------
// Voice & Submix Tracking Tables
// ---------------------------------------------------------------------------

enum class SampleKind : uint8_t {
    Unknown = 0,
    Pcm16 = 1,
    Float32 = 2,
    Pcm24 = 3,
    Pcm32 = 4,
};

struct SubmixInfo {
    bool used = false;
    bool alive = false;
    uint32_t id = 0;
    IXAudio2Voice* ptr = nullptr;
    uint32_t channels = 0;
    uint32_t sampleRate = 0;
    uint32_t stage = 0;
    uint32_t sendTargetId = 0;  // 0 = master, >0 = submix id
    float volume = 1.0f;
    float lastLoggedVol = 1.0f;
    uint32_t sourceCount = 0;
    uint64_t routedBytes = 0;
    uint64_t routedSubmits = 0;
};

struct SourceInfo {
    bool used = false;
    bool alive = false;
    uint32_t id = 0;
    IXAudio2Voice* ptr = nullptr;
    uint16_t formatTag = 0;
    SampleKind sampleKind = SampleKind::Unknown;
    uint16_t channels = 0;
    uint32_t sampleRate = 0;
    uint16_t bitsPerSample = 0;
    uint16_t blockAlign = 0;
    uint32_t flags = 0;
    uint32_t sendTargetId = 0;  // 0 = master, >0 = submix id
    float volume = 1.0f;
    float lastLoggedVol = 1.0f;
    uint64_t submitCount = 0;
    uint64_t totalBytes = 0;
    uint32_t minChunkBytes = 0xFFFFFFFFu;
    uint32_t maxChunkBytes = 0;
    float peakRms = 0.0f;
    float lastRms = 0.0f;
    ULONGLONG createdAtMs = 0;
    ULONGLONG lastSubmitMs = 0;
    int wavSlot = -1;
};

constexpr int kMaxSubmixes = 256;
constexpr int kMaxSources = 2048;

SubmixInfo g_submixes[kMaxSubmixes];
SourceInfo g_sources[kMaxSources];

uint32_t g_nextSubmixId = 1;
uint32_t g_nextSourceId = 1;
uint32_t g_masterCount = 0;
uint32_t g_totalSubmixCreated = 0;
uint32_t g_totalSourceCreated = 0;

// ---------------------------------------------------------------------------
// WAV Sample Capture Slots (RAM-buffered, flushed by background thread)
// ---------------------------------------------------------------------------

constexpr int kMaxWavSlots = 24;
constexpr uint32_t kMaxWavDurationSec = 12;
constexpr uint32_t kMaxWavBytesPerSlot = 48000u * 2u * 2u * kMaxWavDurationSec; // ~2.3 MB PCM16 stereo max

struct WavCaptureSlot {
    bool allocated = false;
    bool readyToFlush = false;
    bool flushed = false;
    uint32_t sourceId = 0;
    uint32_t submixId = 0;
    uint16_t channels = 0;
    uint32_t sampleRate = 0;
    uint32_t windowTag = 0;  // 0=early, 1=t>=60s, 2=t>=120s
    uint32_t bytesWritten = 0;
    uint32_t bytesCap = 0;
    ULONGLONG lastWriteMs = 0;
    int16_t* pcm16 = nullptr;
};

WavCaptureSlot g_wavSlots[kMaxWavSlots];

// ---------------------------------------------------------------------------
// Helpers: Timing & Logging
// ---------------------------------------------------------------------------

ULONGLONG ElapsedMs() {
    if (g_startTick == 0) return 0;
    return GetTickCount64() - g_startTick;
}

void LogLineLocked(const char* fmt, ...) {
    if (!g_logFile) return;
    double sec = static_cast<double>(ElapsedMs()) / 1000.0;
    std::fprintf(g_logFile, "[+%7.2fs] ", sec);
    va_list args;
    va_start(args, fmt);
    std::vfprintf(g_logFile, fmt, args);
    va_end(args);
    std::fprintf(g_logFile, "\n");
    std::fflush(g_logFile);
}

void LogLine(const char* fmt, ...) {
    if (!g_lockReady) return;
    EnterCriticalSection(&g_lock);
    if (g_logFile) {
        double sec = static_cast<double>(ElapsedMs()) / 1000.0;
        std::fprintf(g_logFile, "[+%7.2fs] ", sec);
        va_list args;
        va_start(args, fmt);
        std::vfprintf(g_logFile, fmt, args);
        va_end(args);
        std::fprintf(g_logFile, "\n");
        std::fflush(g_logFile);
    }
    LeaveCriticalSection(&g_lock);
}

void InitPathsAndLog() {
    if (g_logFile) return;

    wchar_t selfPath[MAX_PATH] = {};
    if (g_selfModule && GetModuleFileNameW(g_selfModule, selfPath, MAX_PATH) > 0) {
        wchar_t* lastSlash = std::wcsrchr(selfPath, L'\\');
        if (lastSlash) *lastSlash = L'\0';

        // If placed in ...\data\, write logs to parent game root directory
        wchar_t* parentSlash = std::wcsrchr(selfPath, L'\\');
        if (parentSlash && _wcsicmp(parentSlash + 1, L"data") == 0) {
            *parentSlash = L'\0';
        }
        wcsncpy_s(g_gameRoot, MAX_PATH, selfPath, _TRUNCATE);
    } else {
        GetCurrentDirectoryW(MAX_PATH, g_gameRoot);
    }

    _snwprintf_s(g_logPath, MAX_PATH, _TRUNCATE, L"%s\\xaudio2_probe.log", g_gameRoot);
    _snwprintf_s(g_wavDir, MAX_PATH, _TRUNCATE, L"%s\\xaudio2_probe_wavs", g_gameRoot);

    g_logFile = _wfopen(g_logPath, L"w");
    if (!g_logFile) {
        // Fallback to temp directory if game directory is read-only
        wchar_t tmp[MAX_PATH] = {};
        if (GetTempPathW(MAX_PATH, tmp) > 0) {
            _snwprintf_s(g_logPath, MAX_PATH, _TRUNCATE, L"%sxaudio2_probe.log", tmp);
            _snwprintf_s(g_wavDir, MAX_PATH, _TRUNCATE, L"%sxaudio2_probe_wavs", tmp);
            g_logFile = _wfopen(g_logPath, L"w");
        }
    }

    if (g_logFile) {
        wchar_t exePath[MAX_PATH] = {};
        GetModuleFileNameW(nullptr, exePath, MAX_PATH);
        char exeUtf8[MAX_PATH * 2] = {};
        WideCharToMultiByte(CP_UTF8, 0, exePath, -1, exeUtf8, sizeof(exeUtf8), nullptr, nullptr);
        LogLineLocked("============================================================");
        LogLineLocked("NBA 2K27 XAudio2.9 Offline Probe v0.2 (S8/S5/S14 Mono Target) attached");
        LogLineLocked("Host EXE: %s", exeUtf8);
        LogLineLocked("============================================================");
    }
}

SampleKind ClassifyFormat(const WAVEFORMATEX* wf) {
    if (!wf) return SampleKind::Unknown;
    if (wf->wFormatTag == WAVE_FORMAT_PCM) {
        if (wf->wBitsPerSample == 16) return SampleKind::Pcm16;
        if (wf->wBitsPerSample == 24) return SampleKind::Pcm24;
        if (wf->wBitsPerSample == 32) return SampleKind::Pcm32;
        return SampleKind::Unknown;
    }
    if (wf->wFormatTag == WAVE_FORMAT_IEEE_FLOAT && wf->wBitsPerSample == 32) {
        return SampleKind::Float32;
    }
    if (wf->wFormatTag == WAVE_FORMAT_EXTENSIBLE && wf->cbSize >= 22) {
        static const GUID kSubtypePcm = {
            0x00000001u, 0x0000u, 0x0010u, {0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71}};
        static const GUID kSubtypeIeeeFloat = {
            0x00000003u, 0x0000u, 0x0010u, {0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71}};
        const auto* ext = reinterpret_cast<const WAVEFORMATEXTENSIBLE*>(wf);
        if (std::memcmp(&ext->SubFormat, &kSubtypeIeeeFloat, sizeof(GUID)) == 0 &&
            wf->wBitsPerSample == 32) {
            return SampleKind::Float32;
        }
        if (std::memcmp(&ext->SubFormat, &kSubtypePcm, sizeof(GUID)) == 0) {
            if (wf->wBitsPerSample == 16) return SampleKind::Pcm16;
            if (wf->wBitsPerSample == 24) return SampleKind::Pcm24;
            if (wf->wBitsPerSample == 32) return SampleKind::Pcm32;
        }
    }
    return SampleKind::Unknown;
}

const char* SampleKindName(SampleKind k) {
    switch (k) {
        case SampleKind::Pcm16: return "PCM16";
        case SampleKind::Float32: return "FLT32";
        case SampleKind::Pcm24: return "PCM24";
        case SampleKind::Pcm32: return "PCM32";
        default: return "OTHER";
    }
}

uint32_t FindSubmixIdLocked(IXAudio2Voice* ptr) {
    if (!ptr) return 0;
    for (int i = 0; i < kMaxSubmixes; ++i) {
        if (g_submixes[i].used && g_submixes[i].ptr == ptr) {
            return g_submixes[i].id;
        }
    }
    return 0;
}

SubmixInfo* FindSubmixByPtrLocked(IXAudio2Voice* ptr) {
    if (!ptr) return nullptr;
    for (int i = 0; i < kMaxSubmixes; ++i) {
        if (g_submixes[i].used && g_submixes[i].ptr == ptr) {
            return &g_submixes[i];
        }
    }
    return nullptr;
}

SubmixInfo* FindSubmixByIdLocked(uint32_t id) {
    if (id == 0) return nullptr;
    for (int i = 0; i < kMaxSubmixes; ++i) {
        if (g_submixes[i].used && g_submixes[i].id == id) {
            return &g_submixes[i];
        }
    }
    return nullptr;
}

SourceInfo* FindSourceByPtrLocked(IXAudio2Voice* ptr) {
    if (!ptr) return nullptr;
    // Prefer alive match first (handles pointer reuse after DestroyVoice)
    for (int i = 0; i < kMaxSources; ++i) {
        if (g_sources[i].used && g_sources[i].alive && g_sources[i].ptr == ptr) {
            return &g_sources[i];
        }
    }
    return nullptr;
}

uint32_t FirstSendSubmixIdLocked(const XAUDIO2_VOICE_SENDS* sends) {
    if (!sends || sends->SendCount == 0 || !sends->pSends) return 0;
    for (UINT32 i = 0; i < sends->SendCount; ++i) {
        uint32_t sid = FindSubmixIdLocked(sends->pSends[i].pOutputVoice);
        if (sid != 0) return sid;
    }
    return 0;
}

float ComputeBufferRms(const BYTE* data, uint32_t bytes, SampleKind kind) {
    if (!data || bytes < 4) return 0.0f;
    double sumSq = 0.0;
    uint32_t n = 0;
    if (kind == SampleKind::Float32) {
        uint32_t total = bytes / 4u;
        uint32_t step = total > 512u ? total / 512u : 1u;
        const auto* f = reinterpret_cast<const float*>(data);
        for (uint32_t i = 0; i < total; i += step) {
            float v = f[i];
            if (std::isfinite(v)) {
                sumSq += static_cast<double>(v) * static_cast<double>(v);
                ++n;
            }
        }
    } else if (kind == SampleKind::Pcm16) {
        uint32_t total = bytes / 2u;
        uint32_t step = total > 512u ? total / 512u : 1u;
        const auto* s = reinterpret_cast<const int16_t*>(data);
        for (uint32_t i = 0; i < total; i += step) {
            double v = static_cast<double>(s[i]) / 32768.0;
            sumSq += v * v;
            ++n;
        }
    }
    if (n == 0) return 0.0f;
    return static_cast<float>(std::sqrt(sumSq / static_cast<double>(n)));
}

int MaybeAllocateWavSlotLocked(SourceInfo* src, ULONGLONG nowMs) {
    if (!src || src->wavSlot >= 0) return src ? src->wavSlot : -1;
    if (src->sampleKind != SampleKind::Pcm16 && src->sampleKind != SampleKind::Float32) return -1;
    if (src->channels == 0 || src->channels > 8 || src->sampleRate < 8000 || src->sampleRate > 192000) {
        return -1;
    }

    // Skip known non-commentary submixes confirmed in v0.1:
    //   S17, S21 = arena crowd loops; S24 = SFX/UI; S20 = menu BGM
    uint32_t sm = src->sendTargetId;
    if (sm == 17u || sm == 20u || sm == 21u || sm == 24u) {
        return -1;
    }

    int submixLimit = 2;
    if (sm == 8u) submixLimit = 8;        // Primary 1ch 48kHz candidate (Commentary)
    else if (sm == 5u) submixLimit = 4;   // Secondary 1ch 48kHz candidate (PA / chatter)
    else if (sm == 14u) submixLimit = 3;  // Other 1ch 48kHz submix (studio / interview)

    int sameSubmixTotal = 0;
    for (int i = 0; i < kMaxWavSlots; ++i) {
        if (g_wavSlots[i].allocated && g_wavSlots[i].submixId == sm) {
            ++sameSubmixTotal;
        }
    }
    if (sameSubmixTotal >= submixLimit) return -1;
    uint32_t win = (src->channels == 1u) ? 1u : 2u;

    int freeIdx = -1;
    for (int i = 0; i < kMaxWavSlots; ++i) {
        if (!g_wavSlots[i].allocated) {
            freeIdx = i;
            break;
        }
    }
    if (freeIdx < 0) return -1;

    uint32_t outCh = src->channels <= 2 ? src->channels : 2u;
    uint32_t capBytes = src->sampleRate * outCh * 2u * kMaxWavDurationSec;
    if (capBytes > kMaxWavBytesPerSlot) capBytes = kMaxWavBytesPerSlot;

    auto* mem = static_cast<int16_t*>(VirtualAlloc(nullptr, capBytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    if (!mem) return -1;

    WavCaptureSlot& slot = g_wavSlots[freeIdx];
    slot.allocated = true;
    slot.readyToFlush = false;
    slot.flushed = false;
    slot.sourceId = src->id;
    slot.submixId = src->sendTargetId;
    slot.channels = static_cast<uint16_t>(outCh);
    slot.sampleRate = src->sampleRate;
    slot.windowTag = win;
    slot.bytesWritten = 0;
    slot.bytesCap = capBytes;
    slot.lastWriteMs = nowMs;
    slot.pcm16 = mem;

    src->wavSlot = freeIdx;
    return freeIdx;
}

void AppendAudioToWavSlotLocked(SourceInfo* src, const BYTE* data, uint32_t bytes, ULONGLONG nowMs) {
    if (!src || src->wavSlot < 0 || !data || bytes == 0) return;
    WavCaptureSlot& slot = g_wavSlots[src->wavSlot];
    if (!slot.allocated || !slot.pcm16 || slot.readyToFlush || slot.flushed) return;

    uint32_t inCh = src->channels;
    uint32_t outCh = slot.channels;
    if (inCh == 0 || outCh == 0) return;

    uint32_t remainSamples = (slot.bytesCap - slot.bytesWritten) / 2u;
    if (remainSamples < outCh) {
        slot.readyToFlush = true;
        return;
    }

    int16_t* dst = slot.pcm16 + (slot.bytesWritten / 2u);
    uint32_t dstPos = 0;

    if (src->sampleKind == SampleKind::Float32) {
        uint32_t frames = bytes / (4u * inCh);
        const auto* f = reinterpret_cast<const float*>(data);
        for (uint32_t fr = 0; fr < frames && (dstPos + outCh) <= remainSamples; ++fr) {
            if (inCh == outCh) {
                for (uint32_t c = 0; c < outCh; ++c) {
                    float v = f[fr * inCh + c];
                    if (v > 1.0f) v = 1.0f;
                    else if (v < -1.0f) v = -1.0f;
                    dst[dstPos++] = static_cast<int16_t>(v * 32767.0f);
                }
            } else {
                // Multi-channel (>2ch) fold-down to stereo for preview WAV
                float l = f[fr * inCh + 0];
                float r = f[fr * inCh + 1];
                if (inCh >= 3) {
                    float c = f[fr * inCh + 2] * 0.707f;
                    l += c;
                    r += c;
                }
                if (l > 1.0f) l = 1.0f; else if (l < -1.0f) l = -1.0f;
                if (r > 1.0f) r = 1.0f; else if (r < -1.0f) r = -1.0f;
                dst[dstPos++] = static_cast<int16_t>(l * 32767.0f);
                dst[dstPos++] = static_cast<int16_t>(r * 32767.0f);
            }
        }
    } else if (src->sampleKind == SampleKind::Pcm16) {
        uint32_t frames = bytes / (2u * inCh);
        const auto* s = reinterpret_cast<const int16_t*>(data);
        for (uint32_t fr = 0; fr < frames && (dstPos + outCh) <= remainSamples; ++fr) {
            if (inCh == outCh) {
                for (uint32_t c = 0; c < outCh; ++c) {
                    dst[dstPos++] = s[fr * inCh + c];
                }
            } else {
                int32_t l = s[fr * inCh + 0];
                int32_t r = s[fr * inCh + 1];
                if (inCh >= 3) {
                    int32_t c = (static_cast<int32_t>(s[fr * inCh + 2]) * 707) / 1000;
                    l += c;
                    r += c;
                }
                if (l > 32767) l = 32767; else if (l < -32768) l = -32768;
                if (r > 32767) r = 32767; else if (r < -32768) r = -32768;
                dst[dstPos++] = static_cast<int16_t>(l);
                dst[dstPos++] = static_cast<int16_t>(r);
            }
        }
    }

    slot.bytesWritten += dstPos * 2u;
    slot.lastWriteMs = nowMs;
    if (slot.bytesWritten + outCh * 2u >= slot.bytesCap) {
        slot.readyToFlush = true;
    }
}

void WriteWavFile(const WavCaptureSlot& slot, int slotIdx) {
    if (!slot.pcm16 || slot.bytesWritten < 1600u) return;
    CreateDirectoryW(g_wavDir, nullptr);

    wchar_t path[MAX_PATH] = {};
    _snwprintf_s(
        path, MAX_PATH, _TRUNCATE,
        L"%s\\w%u_slot%02d_V%u_S%u_%uch_%uhz.wav",
        g_wavDir, slot.windowTag, slotIdx, slot.sourceId,
        slot.submixId, static_cast<unsigned>(slot.channels), slot.sampleRate);

    FILE* fp = _wfopen(path, L"wb");
    if (!fp) return;

    uint32_t dataSize = slot.bytesWritten;
    uint32_t riffSize = 36u + dataSize;
    uint16_t audioFmt = 1; // PCM16
    uint16_t numCh = slot.channels;
    uint32_t sr = slot.sampleRate;
    uint16_t bits = 16;
    uint16_t blockAlign = static_cast<uint16_t>(numCh * (bits / 8u));
    uint32_t byteRate = sr * blockAlign;
    uint32_t fmtChunkSize = 16u;

    std::fwrite("RIFF", 1, 4, fp);
    std::fwrite(&riffSize, 4, 1, fp);
    std::fwrite("WAVE", 1, 4, fp);
    std::fwrite("fmt ", 1, 4, fp);
    std::fwrite(&fmtChunkSize, 4, 1, fp);
    std::fwrite(&audioFmt, 2, 1, fp);
    std::fwrite(&numCh, 2, 1, fp);
    std::fwrite(&sr, 4, 1, fp);
    std::fwrite(&byteRate, 4, 1, fp);
    std::fwrite(&blockAlign, 2, 1, fp);
    std::fwrite(&bits, 2, 1, fp);
    std::fwrite("data", 1, 4, fp);
    std::fwrite(&dataSize, 4, 1, fp);
    std::fwrite(slot.pcm16, 1, dataSize, fp);
    std::fclose(fp);

    double durSec = byteRate > 0 ? static_cast<double>(dataSize) / static_cast<double>(byteRate) : 0.0;
    LogLine("WAV_SAVED slot=%02d V%u -> S%u %uch %uHz %.2fs",
            slotIdx, slot.sourceId, slot.submixId,
            static_cast<unsigned>(numCh), sr, durSec);
}

void FlushSummaryAndWavs(bool forceFlushAllWavs) {
    if (!g_lockReady) return;
    ULONGLONG nowMs = ElapsedMs();

    // Flush any completed (or timed-out) WAV slots outside the hot audio lock
    for (int i = 0; i < kMaxWavSlots; ++i) {
        WavCaptureSlot copy{};
        bool shouldFlush = false;
        EnterCriticalSection(&g_lock);
        WavCaptureSlot& s = g_wavSlots[i];
        if (s.allocated && !s.flushed && s.pcm16) {
            bool stale = (s.bytesWritten > 3200u) && ((nowMs - s.lastWriteMs) > 4000ULL);
            if (s.readyToFlush || stale || (forceFlushAllWavs && s.bytesWritten > 1600u)) {
                s.readyToFlush = true;
                s.flushed = true;
                copy = s;
                shouldFlush = true;
            }
        }
        LeaveCriticalSection(&g_lock);

        if (shouldFlush) {
            WriteWavFile(copy, i);
            VirtualFree(copy.pcm16, 0, MEM_RELEASE);
            EnterCriticalSection(&g_lock);
            g_wavSlots[i].pcm16 = nullptr;
            LeaveCriticalSection(&g_lock);
        }
    }

    // Write structured voice summary table
    EnterCriticalSection(&g_lock);
    if (g_logFile) {
        uint32_t aliveSub = 0, aliveSrc = 0;
        for (int i = 0; i < kMaxSubmixes; ++i) if (g_submixes[i].used && g_submixes[i].alive) ++aliveSub;
        for (int i = 0; i < kMaxSources; ++i) if (g_sources[i].used && g_sources[i].alive) ++aliveSrc;

        LogLineLocked("----- SUMMARY: Masters=%u Submix(total=%u,alive=%u) Source(total=%u,alive=%u) -----",
                      g_masterCount, g_totalSubmixCreated, aliveSub, g_totalSourceCreated, aliveSrc);

        for (int i = 0; i < kMaxSubmixes; ++i) {
            const SubmixInfo& sm = g_submixes[i];
            if (!sm.used) continue;
            LogLineLocked("  SUBMIX S%-2u [%s] %uch %uHz stage=%u -> S%u vol=%.2f srcCount=%u submits=%llu bytes=%llu",
                          sm.id, sm.alive ? "LIVE" : "DEAD",
                          sm.channels, sm.sampleRate, sm.stage, sm.sendTargetId,
                          sm.volume, sm.sourceCount,
                          static_cast<unsigned long long>(sm.routedSubmits),
                          static_cast<unsigned long long>(sm.routedBytes));
        }

        // Top 20 SourceVoices by totalBytes
        int topIdx[20];
        int topN = 0;
        for (int i = 0; i < kMaxSources; ++i) {
            if (!g_sources[i].used || g_sources[i].submitCount == 0) continue;
            int pos = topN;
            if (topN < 20) {
                ++topN;
            } else if (g_sources[i].totalBytes <= g_sources[topIdx[19]].totalBytes) {
                continue;
            } else {
                pos = 19;
            }
            while (pos > 0 && g_sources[i].totalBytes > g_sources[topIdx[pos - 1]].totalBytes) {
                topIdx[pos] = topIdx[pos - 1];
                --pos;
            }
            topIdx[pos] = i;
        }

        for (int k = 0; k < topN; ++k) {
            const SourceInfo& sv = g_sources[topIdx[k]];
            double byteRate = static_cast<double>(sv.sampleRate) *
                              static_cast<double>(sv.blockAlign > 0 ? sv.blockAlign : 2);
            double totalSec = byteRate > 0.0 ? static_cast<double>(sv.totalBytes) / byteRate : 0.0;
            double avgChunkMs = (sv.submitCount > 0 && byteRate > 0.0)
                                    ? (static_cast<double>(sv.totalBytes) / static_cast<double>(sv.submitCount) / byteRate * 1000.0)
                                    : 0.0;
            LogLineLocked("  SRC V%-4u [%s] %s %uch %uHz -> S%-2u vol=%.2f submits=%-6llu sec=%6.2f avgChunk=%5.1fms peakRms=%.3f",
                          sv.id, sv.alive ? "LIVE" : "DEAD",
                          SampleKindName(sv.sampleKind),
                          static_cast<unsigned>(sv.channels), sv.sampleRate,
                          sv.sendTargetId, sv.volume,
                          static_cast<unsigned long long>(sv.submitCount),
                          totalSec, avgChunkMs, sv.peakRms);
        }
    }
    LeaveCriticalSection(&g_lock);
}

DWORD WINAPI ReporterThreadProc(LPVOID) {
    int ticks = 0;
    while (!g_stopReporter.load(std::memory_order_relaxed)) {
        Sleep(1000);
        ++ticks;
        if (ticks % 5 == 0) {
            FlushSummaryAndWavs(false);
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Vtable Hooks
// ---------------------------------------------------------------------------

HRESULT STDMETHODCALLTYPE Hook_SrcSetOutputVoices(IXAudio2Voice* This, const XAUDIO2_VOICE_SENDS* pSendList) {
    void** vtbl = *reinterpret_cast<void***>(This);
    auto orig = reinterpret_cast<PfnSetOutputVoices>(g_hkSrcSetOutputVoices.find(vtbl));
    HRESULT hr = orig ? orig(This, pSendList) : E_FAIL;
    if (SUCCEEDED(hr) && g_lockReady) {
        EnterCriticalSection(&g_lock);
        SourceInfo* sv = FindSourceByPtrLocked(This);
        if (sv) {
            uint32_t newTarget = FirstSendSubmixIdLocked(pSendList);
            if (newTarget != sv->sendTargetId) {
                sv->sendTargetId = newTarget;
                if (SubmixInfo* sm = FindSubmixByIdLocked(newTarget)) {
                    sm->sourceCount++;
                }
                if (sv->id <= 120) {
                    LogLineLocked("ROUTE V%u -> S%u (sendCount=%u)",
                                  sv->id, newTarget, pSendList ? pSendList->SendCount : 0u);
                }
            }
        }
        LeaveCriticalSection(&g_lock);
    }
    return hr;
}

HRESULT STDMETHODCALLTYPE Hook_SrcSetVolume(IXAudio2Voice* This, float Volume, UINT32 OperationSet) {
    void** vtbl = *reinterpret_cast<void***>(This);
    auto orig = reinterpret_cast<PfnSetVolume>(g_hkSrcSetVolume.find(vtbl));
    HRESULT hr = orig ? orig(This, Volume, OperationSet) : E_FAIL;
    if (SUCCEEDED(hr) && g_lockReady) {
        EnterCriticalSection(&g_lock);
        SourceInfo* sv = FindSourceByPtrLocked(This);
        if (sv) {
            sv->volume = Volume;
            if (g_totalSourceCreated <= 64 && std::fabs(Volume - sv->lastLoggedVol) >= 0.05f) {
                sv->lastLoggedVol = Volume;
                LogLineLocked("VOL_SRC V%u (S%u, %uch %uHz) vol=%.3f",
                              sv->id, sv->sendTargetId,
                              static_cast<unsigned>(sv->channels), sv->sampleRate, Volume);
            }
        }
        LeaveCriticalSection(&g_lock);
    }
    return hr;
}

void STDMETHODCALLTYPE Hook_SrcDestroyVoice(IXAudio2Voice* This) {
    void** vtbl = *reinterpret_cast<void***>(This);
    auto orig = reinterpret_cast<PfnDestroyVoice>(g_hkSrcDestroyVoice.find(vtbl));
    if (g_lockReady) {
        EnterCriticalSection(&g_lock);
        SourceInfo* sv = FindSourceByPtrLocked(This);
        if (sv) {
            sv->alive = false;
            if (sv->wavSlot >= 0) {
                g_wavSlots[sv->wavSlot].readyToFlush = true;
            }
            if (sv->channels == 1u || sv->sendTargetId == 8u || sv->sendTargetId == 5u ||
                sv->sendTargetId == 14u || sv->sendTargetId == 4u || sv->sendTargetId == 25u) {
                ULONGLONG nowMs = ElapsedMs();
                double lifeSec = static_cast<double>(nowMs - sv->createdAtMs) / 1000.0;
                double submitSpanSec = sv->lastSubmitMs >= sv->createdAtMs
                                           ? static_cast<double>(sv->lastSubmitMs - sv->createdAtMs) / 1000.0
                                           : 0.0;
                double byteRate = static_cast<double>(sv->sampleRate) *
                                  static_cast<double>(sv->blockAlign > 0 ? sv->blockAlign : 2);
                double audioSec = byteRate > 0.0 ? static_cast<double>(sv->totalBytes) / byteRate : 0.0;
                LogLineLocked("END_VOICE V%-4u -> S%-2u %uch submits=%llu audio=%.2fs submitSpan=%.2fs life=%.2fs rms=%.3f",
                              sv->id, sv->sendTargetId, static_cast<unsigned>(sv->channels),
                              static_cast<unsigned long long>(sv->submitCount),
                              audioSec, submitSpanSec, lifeSec, sv->peakRms);
            }
        }
        LeaveCriticalSection(&g_lock);
    }
    if (orig) orig(This);
}

HRESULT STDMETHODCALLTYPE Hook_SrcSubmitSourceBuffer(
    IXAudio2SourceVoice* This,
    const XAUDIO2_BUFFER* pBuffer,
    const XAUDIO2_BUFFER_WMA* pBufferWMA)
{
    void** vtbl = *reinterpret_cast<void***>(This);
    auto orig = reinterpret_cast<PfnSubmitSourceBuffer>(g_hkSrcSubmitSourceBuffer.find(vtbl));

    if (pBuffer && pBuffer->pAudioData && pBuffer->AudioBytes > 0 && g_lockReady) {
        ULONGLONG nowMs = ElapsedMs();
        EnterCriticalSection(&g_lock);
        SourceInfo* sv = FindSourceByPtrLocked(This);
        if (sv) {
            sv->submitCount++;
            sv->totalBytes += pBuffer->AudioBytes;
            if (pBuffer->AudioBytes < sv->minChunkBytes) sv->minChunkBytes = pBuffer->AudioBytes;
            if (pBuffer->AudioBytes > sv->maxChunkBytes) sv->maxChunkBytes = pBuffer->AudioBytes;
            sv->lastSubmitMs = nowMs;

            if (SubmixInfo* sm = FindSubmixByIdLocked(sv->sendTargetId)) {
                sm->routedBytes += pBuffer->AudioBytes;
                sm->routedSubmits++;
            }

            float rms = ComputeBufferRms(pBuffer->pAudioData, pBuffer->AudioBytes, sv->sampleKind);
            sv->lastRms = rms;
            if (rms > sv->peakRms) sv->peakRms = rms;

            // Only allocate WAV capture once this voice actually produces audible signal
            if (sv->wavSlot < 0 && rms >= 0.004f) {
                MaybeAllocateWavSlotLocked(sv, nowMs);
            }
            if (sv->wavSlot >= 0) {
                AppendAudioToWavSlotLocked(sv, pBuffer->pAudioData, pBuffer->AudioBytes, nowMs);
            }
        }
        LeaveCriticalSection(&g_lock);
    }

    return orig ? orig(This, pBuffer, pBufferWMA) : E_FAIL;
}

HRESULT STDMETHODCALLTYPE Hook_SubSetOutputVoices(IXAudio2Voice* This, const XAUDIO2_VOICE_SENDS* pSendList) {
    void** vtbl = *reinterpret_cast<void***>(This);
    auto orig = reinterpret_cast<PfnSetOutputVoices>(g_hkSubSetOutputVoices.find(vtbl));
    HRESULT hr = orig ? orig(This, pSendList) : E_FAIL;
    if (SUCCEEDED(hr) && g_lockReady) {
        EnterCriticalSection(&g_lock);
        SubmixInfo* sm = FindSubmixByPtrLocked(This);
        if (sm) {
            sm->sendTargetId = FirstSendSubmixIdLocked(pSendList);
            LogLineLocked("ROUTE_SUBMIX S%u -> S%u", sm->id, sm->sendTargetId);
        }
        LeaveCriticalSection(&g_lock);
    }
    return hr;
}

HRESULT STDMETHODCALLTYPE Hook_SubSetVolume(IXAudio2Voice* This, float Volume, UINT32 OperationSet) {
    void** vtbl = *reinterpret_cast<void***>(This);
    auto orig = reinterpret_cast<PfnSetVolume>(g_hkSubSetVolume.find(vtbl));
    HRESULT hr = orig ? orig(This, Volume, OperationSet) : E_FAIL;
    if (SUCCEEDED(hr) && g_lockReady) {
        EnterCriticalSection(&g_lock);
        SubmixInfo* sm = FindSubmixByPtrLocked(This);
        if (sm) {
            sm->volume = Volume;
            if (std::fabs(Volume - sm->lastLoggedVol) >= 0.02f) {
                sm->lastLoggedVol = Volume;
                LogLineLocked("VOL_SUBMIX S%u (%uch %uHz stage=%u) vol=%.3f",
                              sm->id, sm->channels, sm->sampleRate, sm->stage, Volume);
            }
        }
        LeaveCriticalSection(&g_lock);
    }
    return hr;
}

void STDMETHODCALLTYPE Hook_SubDestroyVoice(IXAudio2Voice* This) {
    void** vtbl = *reinterpret_cast<void***>(This);
    auto orig = reinterpret_cast<PfnDestroyVoice>(g_hkSubDestroyVoice.find(vtbl));
    if (g_lockReady) {
        EnterCriticalSection(&g_lock);
        SubmixInfo* sm = FindSubmixByPtrLocked(This);
        if (sm) sm->alive = false;
        LeaveCriticalSection(&g_lock);
    }
    if (orig) orig(This);
}

HRESULT STDMETHODCALLTYPE Hook_CreateSourceVoice(
    IXAudio2* This,
    IXAudio2SourceVoice** ppSourceVoice,
    const WAVEFORMATEX* pSourceFormat,
    UINT32 Flags,
    float MaxFrequencyRatio,
    IXAudio2VoiceCallback* pCallback,
    const XAUDIO2_VOICE_SENDS* pSendList,
    const XAUDIO2_EFFECT_CHAIN* pEffectChain)
{
    void** vtbl = *reinterpret_cast<void***>(This);
    auto orig = reinterpret_cast<PfnCreateSourceVoice>(g_hkCreateSourceVoice.find(vtbl));
    HRESULT hr = orig ? orig(This, ppSourceVoice, pSourceFormat, Flags, MaxFrequencyRatio,
                             pCallback, pSendList, pEffectChain)
                      : E_FAIL;

    if (SUCCEEDED(hr) && ppSourceVoice && *ppSourceVoice && g_lockReady) {
        IXAudio2SourceVoice* svPtr = *ppSourceVoice;
        void** svVtbl = *reinterpret_cast<void***>(svPtr);

        EnterCriticalSection(&g_lock);
        g_hkSrcSetOutputVoices.install(svVtbl, 1, reinterpret_cast<void*>(&Hook_SrcSetOutputVoices));
        g_hkSrcSetVolume.install(svVtbl, 12, reinterpret_cast<void*>(&Hook_SrcSetVolume));
        g_hkSrcDestroyVoice.install(svVtbl, 18, reinterpret_cast<void*>(&Hook_SrcDestroyVoice));
        g_hkSrcSubmitSourceBuffer.install(svVtbl, 21, reinterpret_cast<void*>(&Hook_SrcSubmitSourceBuffer));

        ++g_totalSourceCreated;
        uint32_t newId = g_nextSourceId++;
        uint32_t targetSubmix = FirstSendSubmixIdLocked(pSendList);
        if (SubmixInfo* sm = FindSubmixByIdLocked(targetSubmix)) {
            sm->sourceCount++;
        }

        // Find free slot (or reuse oldest dead slot without WAV capture)
        int slot = -1;
        for (int i = 0; i < kMaxSources; ++i) {
            if (!g_sources[i].used) {
                slot = i;
                break;
            }
        }
        if (slot < 0) {
            for (int i = 0; i < kMaxSources; ++i) {
                if (!g_sources[i].alive && g_sources[i].wavSlot < 0) {
                    slot = i;
                    break;
                }
            }
        }

        SampleKind kind = ClassifyFormat(pSourceFormat);
        if (slot >= 0) {
            SourceInfo& s = g_sources[slot];
            s = SourceInfo{};
            s.used = true;
            s.alive = true;
            s.id = newId;
            s.ptr = svPtr;
            s.formatTag = pSourceFormat ? pSourceFormat->wFormatTag : 0;
            s.sampleKind = kind;
            s.channels = pSourceFormat ? pSourceFormat->nChannels : 0;
            s.sampleRate = pSourceFormat ? pSourceFormat->nSamplesPerSec : 0;
            s.bitsPerSample = pSourceFormat ? pSourceFormat->wBitsPerSample : 0;
            s.blockAlign = pSourceFormat ? pSourceFormat->nBlockAlign : 0;
            s.flags = Flags;
            s.sendTargetId = targetSubmix;
            s.createdAtMs = ElapsedMs();
            s.wavSlot = -1;
        }

        bool isCandidate = (pSourceFormat && pSourceFormat->nChannels == 1u) ||
                           targetSubmix == 8u || targetSubmix == 5u || targetSubmix == 14u ||
                           targetSubmix == 4u || targetSubmix == 25u;
        if (isCandidate || newId <= 40 || (newId % 200 == 0)) {
            LogLineLocked("CREATE_SRC V%-4u ptr=%p fmt=0x%04X(%s) %uch %uHz %ubit -> S%u flags=0x%X cb=%p fx=%u",
                          newId, svPtr,
                          pSourceFormat ? pSourceFormat->wFormatTag : 0u,
                          SampleKindName(kind),
                          pSourceFormat ? pSourceFormat->nChannels : 0u,
                          pSourceFormat ? pSourceFormat->nSamplesPerSec : 0u,
                          pSourceFormat ? pSourceFormat->wBitsPerSample : 0u,
                          targetSubmix, Flags, pCallback,
                          pEffectChain ? pEffectChain->EffectCount : 0u);
        }
        LeaveCriticalSection(&g_lock);
    }

    return hr;
}

HRESULT STDMETHODCALLTYPE Hook_CreateSubmixVoice(
    IXAudio2* This,
    IXAudio2SubmixVoice** ppSubmixVoice,
    UINT32 InputChannels,
    UINT32 InputSampleRate,
    UINT32 Flags,
    UINT32 ProcessingStage,
    const XAUDIO2_VOICE_SENDS* pSendList,
    const XAUDIO2_EFFECT_CHAIN* pEffectChain)
{
    void** vtbl = *reinterpret_cast<void***>(This);
    auto orig = reinterpret_cast<PfnCreateSubmixVoice>(g_hkCreateSubmixVoice.find(vtbl));
    HRESULT hr = orig ? orig(This, ppSubmixVoice, InputChannels, InputSampleRate,
                             Flags, ProcessingStage, pSendList, pEffectChain)
                      : E_FAIL;

    if (SUCCEEDED(hr) && ppSubmixVoice && *ppSubmixVoice && g_lockReady) {
        IXAudio2SubmixVoice* smPtr = *ppSubmixVoice;
        void** smVtbl = *reinterpret_cast<void***>(smPtr);

        EnterCriticalSection(&g_lock);
        g_hkSubSetOutputVoices.install(smVtbl, 1, reinterpret_cast<void*>(&Hook_SubSetOutputVoices));
        g_hkSubSetVolume.install(smVtbl, 12, reinterpret_cast<void*>(&Hook_SubSetVolume));
        g_hkSubDestroyVoice.install(smVtbl, 18, reinterpret_cast<void*>(&Hook_SubDestroyVoice));

        ++g_totalSubmixCreated;
        uint32_t newId = g_nextSubmixId++;
        uint32_t targetId = FirstSendSubmixIdLocked(pSendList);

        for (int i = 0; i < kMaxSubmixes; ++i) {
            if (!g_submixes[i].used) {
                SubmixInfo& sm = g_submixes[i];
                sm = SubmixInfo{};
                sm.used = true;
                sm.alive = true;
                sm.id = newId;
                sm.ptr = smPtr;
                sm.channels = InputChannels;
                sm.sampleRate = InputSampleRate;
                sm.stage = ProcessingStage;
                sm.sendTargetId = targetId;
                break;
            }
        }

        LogLineLocked("CREATE_SUBMIX S%-2u ptr=%p %uch %uHz stage=%u -> S%u flags=0x%X fx=%u",
                      newId, smPtr, InputChannels, InputSampleRate, ProcessingStage,
                      targetId, Flags, pEffectChain ? pEffectChain->EffectCount : 0u);
        LeaveCriticalSection(&g_lock);
    }

    return hr;
}

HRESULT STDMETHODCALLTYPE Hook_CreateMasteringVoice(
    IXAudio2* This,
    IXAudio2MasteringVoice** ppMasteringVoice,
    UINT32 InputChannels,
    UINT32 InputSampleRate,
    UINT32 Flags,
    LPCWSTR DeviceId,
    const XAUDIO2_EFFECT_CHAIN* pEffectChain,
    AUDIO_STREAM_CATEGORY StreamCategory)
{
    void** vtbl = *reinterpret_cast<void***>(This);
    auto orig = reinterpret_cast<PfnCreateMasteringVoice>(g_hkCreateMasteringVoice.find(vtbl));
    HRESULT hr = orig ? orig(This, ppMasteringVoice, InputChannels, InputSampleRate,
                             Flags, DeviceId, pEffectChain, StreamCategory)
                      : E_FAIL;

    if (SUCCEEDED(hr) && ppMasteringVoice && *ppMasteringVoice && g_lockReady) {
        XAUDIO2_VOICE_DETAILS det{};
        (*ppMasteringVoice)->GetVoiceDetails(&det);
        EnterCriticalSection(&g_lock);
        ++g_masterCount;
        LogLineLocked("CREATE_MASTER #%u ptr=%p req=(%uch,%uHz) actual=(%uch,%uHz) cat=%u fx=%u",
                      g_masterCount, *ppMasteringVoice,
                      InputChannels, InputSampleRate,
                      det.InputChannels, det.InputSampleRate,
                      static_cast<unsigned>(StreamCategory),
                      pEffectChain ? pEffectChain->EffectCount : 0u);
        LeaveCriticalSection(&g_lock);
    }

    return hr;
}

void HookXAudio2Instance(IXAudio2* pXAudio2) {
    if (!pXAudio2 || !g_lockReady) return;
    void** vtbl = *reinterpret_cast<void***>(pXAudio2);
    EnterCriticalSection(&g_lock);
    bool okSrc = g_hkCreateSourceVoice.install(vtbl, 5, reinterpret_cast<void*>(&Hook_CreateSourceVoice));
    bool okSub = g_hkCreateSubmixVoice.install(vtbl, 6, reinterpret_cast<void*>(&Hook_CreateSubmixVoice));
    bool okMst = g_hkCreateMasteringVoice.install(vtbl, 7, reinterpret_cast<void*>(&Hook_CreateMasteringVoice));
    LogLineLocked("HOOK_IXAUDIO2 ptr=%p vtbl=%p src=%d sub=%d mst=%d",
                  pXAudio2, vtbl, okSrc ? 1 : 0, okSub ? 1 : 0, okMst ? 1 : 0);
    if (!g_reporterThread) {
        g_reporterThread = CreateThread(nullptr, 0, &ReporterThreadProc, nullptr, 0, nullptr);
    }
    LeaveCriticalSection(&g_lock);
}

// ---------------------------------------------------------------------------
// Lazy Loader for xaudio2_9redist_orig.dll (safe outside DllMain loader lock)
// ---------------------------------------------------------------------------

BOOL CALLBACK InitOrigCallback(PINIT_ONCE, PVOID, PVOID*) {
    EnterCriticalSection(&g_lock);
    InitPathsAndLog();
    LeaveCriticalSection(&g_lock);

    wchar_t origPath[MAX_PATH] = {};
    if (g_selfModule && GetModuleFileNameW(g_selfModule, origPath, MAX_PATH) > 0) {
        wchar_t* slash = std::wcsrchr(origPath, L'\\');
        if (slash) {
            *(slash + 1) = L'\0';
            wcsncat_s(origPath, MAX_PATH, L"xaudio2_9redist_orig.dll", _TRUNCATE);
        }
    }

    g_origModule = LoadLibraryW(origPath);
    if (!g_origModule) {
        // Fallback to OS XAudio2_9.dll so audio never breaks even if backup name differs
        g_origModule = LoadLibraryW(L"XAudio2_9.dll");
        LogLine("WARN: failed to load xaudio2_9redist_orig.dll (err=%lu), fell back to system XAudio2_9.dll=%p",
                GetLastError(), g_origModule);
    } else {
        LogLine("Loaded original DLL: xaudio2_9redist_orig.dll (%p)", g_origModule);
    }

    if (g_origModule) {
        auto sym = [](const char* name) -> void* {
            return reinterpret_cast<void*>(GetProcAddress(g_origModule, name));
        };
        g_origXAudio2Create = reinterpret_cast<PfnXAudio2Create>(sym("XAudio2Create"));
        g_origXAudio2CreateWithVersionInfo =
            reinterpret_cast<PfnXAudio2CreateWithVersionInfo>(sym("XAudio2CreateWithVersionInfo"));
        g_origCreateAudioReverb = reinterpret_cast<PfnCreateAudioReverb>(sym("CreateAudioReverb"));
        g_origCreateAudioVolumeMeter =
            reinterpret_cast<PfnCreateAudioVolumeMeter>(sym("CreateAudioVolumeMeter"));
        g_origCreateFX = reinterpret_cast<PfnCreateFX>(sym("CreateFX"));
        g_origX3DAudioCalculate = reinterpret_cast<PfnX3DAudioCalculate>(sym("X3DAudioCalculate"));
        g_origX3DAudioInitialize = reinterpret_cast<PfnX3DAudioInitialize>(sym("X3DAudioInitialize"));
    }

    return TRUE;
}

void EnsureOrigLoaded() {
    InitOnceExecuteOnce(&g_initOnce, &InitOrigCallback, nullptr, nullptr);
}

} // namespace

// ---------------------------------------------------------------------------
// Exported XAudio2.9 Redistributable Entry Points
// ---------------------------------------------------------------------------

extern "C" {

HRESULT WINAPI XAudio2Create(IXAudio2** ppXAudio2, UINT32 Flags, XAUDIO2_PROCESSOR XAudio2Processor) {
    EnsureOrigLoaded();
    if (!g_origXAudio2Create) return E_FAIL;
    HRESULT hr = g_origXAudio2Create(ppXAudio2, Flags, XAudio2Processor);
    LogLine("XAudio2Create(flags=0x%X, proc=0x%X) -> hr=0x%08lX ptr=%p",
            Flags, static_cast<unsigned>(XAudio2Processor),
            static_cast<unsigned long>(hr),
            (ppXAudio2 ? *ppXAudio2 : nullptr));
    if (SUCCEEDED(hr) && ppXAudio2 && *ppXAudio2) {
        HookXAudio2Instance(*ppXAudio2);
    }
    return hr;
}

HRESULT WINAPI XAudio2CreateWithVersionInfo(
    IXAudio2** ppXAudio2, UINT32 Flags, XAUDIO2_PROCESSOR XAudio2Processor, DWORD ntddiVersion)
{
    EnsureOrigLoaded();
    HRESULT hr = E_FAIL;
    if (g_origXAudio2CreateWithVersionInfo) {
        hr = g_origXAudio2CreateWithVersionInfo(ppXAudio2, Flags, XAudio2Processor, ntddiVersion);
    } else if (g_origXAudio2Create) {
        hr = g_origXAudio2Create(ppXAudio2, Flags, XAudio2Processor);
    }
    LogLine("XAudio2CreateWithVersionInfo(flags=0x%X, proc=0x%X, ver=0x%lX) -> hr=0x%08lX ptr=%p",
            Flags, static_cast<unsigned>(XAudio2Processor),
            static_cast<unsigned long>(ntddiVersion),
            static_cast<unsigned long>(hr),
            (ppXAudio2 ? *ppXAudio2 : nullptr));
    if (SUCCEEDED(hr) && ppXAudio2 && *ppXAudio2) {
        HookXAudio2Instance(*ppXAudio2);
    }
    return hr;
}

HRESULT WINAPI CreateAudioReverb(IUnknown** ppApo) {
    EnsureOrigLoaded();
    return g_origCreateAudioReverb ? g_origCreateAudioReverb(ppApo) : E_FAIL;
}

HRESULT WINAPI CreateAudioVolumeMeter(IUnknown** ppApo) {
    EnsureOrigLoaded();
    return g_origCreateAudioVolumeMeter ? g_origCreateAudioVolumeMeter(ppApo) : E_FAIL;
}

HRESULT WINAPI CreateFX(REFCLSID clsid, IUnknown** pEffect, const void* pInitDat, UINT32 InitDataByteSize) {
    EnsureOrigLoaded();
    return g_origCreateFX ? g_origCreateFX(clsid, pEffect, pInitDat, InitDataByteSize) : E_FAIL;
}

void WINAPI X3DAudioCalculate(
    const BYTE* Instance, const void* pListener, const void* pEmitter, UINT32 Flags, void* pDSPSettings)
{
    EnsureOrigLoaded();
    if (g_origX3DAudioCalculate) {
        g_origX3DAudioCalculate(Instance, pListener, pEmitter, Flags, pDSPSettings);
    }
}

HRESULT WINAPI X3DAudioInitialize(UINT32 SpeakerChannelMask, float SpeedOfSound, BYTE* Instance) {
    EnsureOrigLoaded();
    return g_origX3DAudioInitialize ? g_origX3DAudioInitialize(SpeakerChannelMask, SpeedOfSound, Instance) : E_FAIL;
}

BOOL WINAPI DllMain(HINSTANCE hinstDLL, DWORD fdwReason, LPVOID lpReserved) {
    if (fdwReason == DLL_PROCESS_ATTACH) {
        DisableThreadLibraryCalls(hinstDLL);
        g_selfModule = hinstDLL;
        g_startTick = GetTickCount64();
        InitializeCriticalSection(&g_lock);
        g_lockReady = true;
        // Open log immediately so we can confirm the DLL was loaded even if XAudio2Create isn't called
        EnterCriticalSection(&g_lock);
        InitPathsAndLog();
        LeaveCriticalSection(&g_lock);
    } else if (fdwReason == DLL_PROCESS_DETACH) {
        g_stopReporter.store(true, std::memory_order_relaxed);
        if (!lpReserved) {
            if (g_reporterThread) {
                WaitForSingleObject(g_reporterThread, 2000);
                CloseHandle(g_reporterThread);
                g_reporterThread = nullptr;
            }
            FlushSummaryAndWavs(true);
            if (g_lockReady) {
                EnterCriticalSection(&g_lock);
                if (g_logFile) {
                    LogLineLocked("Probe detached cleanly.");
                    std::fclose(g_logFile);
                    g_logFile = nullptr;
                }
                LeaveCriticalSection(&g_lock);
                DeleteCriticalSection(&g_lock);
                g_lockReady = false;
            }
        } else if (g_lockReady && TryEnterCriticalSection(&g_lock)) {
            if (g_logFile) {
                LogLineLocked("Process terminating; flushing final log.");
                std::fflush(g_logFile);
                std::fclose(g_logFile);
                g_logFile = nullptr;
            }
            LeaveCriticalSection(&g_lock);
        }
    }
    return TRUE;
}

} // extern "C"
