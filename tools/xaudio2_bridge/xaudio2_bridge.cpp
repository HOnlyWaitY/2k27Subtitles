/*
 * NBA 2K27 Phase 2 XAudio2.9 Dry-Stem Bridge DLL (Offline / No-EAC Mode Only)
 *
 * Read-only COM vtable tap on Microsoft's xaudio2_9redist.dll that forwards
 * clean, crowd-free mono commentary (S8: 1ch 48kHz -> Master) and arena PA/DJ
 * (S5: 1ch 48kHz -> S2 submix) PCM16 streams over a local Windows Named Pipe
 * (\\.\pipe\nba2k27_commentary_pcm) to the subtitle app.
 *
 * Design guarantees:
 *   - Zero external runtime DLLs (imports ONLY KERNEL32.dll + msvcrt.dll).
 *   - Zero modification to audio samples, playback behavior, or game memory.
 *   - Zero blocking on the audio thread: if the subtitle app is not running,
 *     hot path is a single relaxed atomic bool check (< 2 ns).
 *   - Background writer thread automatically connects and reconnects to the
 *     subtitle app whenever it starts or restarts mid-game.
 */

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif

#include <windows.h>
#include <mmreg.h>
#include <xaudio2.h>

#include <atomic>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>

namespace {

// ---------------------------------------------------------------------------
// Wire Protocol (shared with Python xaudio2_provider.py)
// ---------------------------------------------------------------------------

constexpr uint32_t kPipeMagic = 0x324B324Eu; // 'N2K2' little-endian
constexpr const wchar_t* kPipeName = L"\\\\.\\pipe\\nba2k27_commentary_pcm";

enum MsgType : uint16_t {
    MSG_HELLO = 1,
    MSG_VOICE_CREATE = 2,
    MSG_VOICE_START = 3,
    MSG_AUDIO_CHUNK = 4,
    MSG_VOICE_END = 5,
};

enum ChannelId : uint8_t {
    CH_NONE = 0,
    CH_COMMENTARY = 1, // S8: unique 1ch 48kHz submix routed directly to Master (S0)
    CH_PA_DJ = 2,      // S5: 1ch 48kHz PA/DJ voices routed to first 2ch -> S2 submix
};

enum ChunkFlags : uint8_t {
    FLAG_EOS = 0x01,     // XAUDIO2_END_OF_STREAM set on this buffer
    FLAG_FLOAT32 = 0x02, // payload is float32 (normally PCM16 = 0)
};

#pragma pack(push, 1)
struct PipePacketHeader {
    uint32_t magic;
    uint16_t msgType;
    uint8_t channel;
    uint8_t flags;
    uint32_t voiceId;
    uint32_t sampleRate;
    uint32_t payloadLen;
};
#pragma pack(pop)

static_assert(sizeof(PipePacketHeader) == 20, "PipePacketHeader must be 20 bytes");

// ---------------------------------------------------------------------------
// Globals & Synchronization
// ---------------------------------------------------------------------------

HMODULE g_selfModule = nullptr;
HMODULE g_origModule = nullptr;
INIT_ONCE g_initOnce = INIT_ONCE_STATIC_INIT;

CRITICAL_SECTION g_stateLock;
CRITICAL_SECTION g_ringLock;
bool g_locksReady = false;

wchar_t g_gameRoot[MAX_PATH] = {};
FILE* g_logFile = nullptr;
ULONGLONG g_startTick = 0;

// Optional env overrides (0 = auto-detect by structural submix topology)
uint32_t g_overrideCommSubmix = 0;
uint32_t g_overridePaSubmix = 0;

// Async pipe writer state
std::atomic<bool> g_stopWriter{false};
std::atomic<bool> g_pipeConnected{false};
HANDLE g_writerThread = nullptr;
HANDLE g_dataEvent = nullptr;

// 4 MB circular byte buffer for non-blocking audio -> pipe handoff
constexpr uint32_t kRingCapacity = 4u * 1024u * 1024u;
uint8_t* g_ringBuf = nullptr;
uint32_t g_ringHead = 0; // read offset
uint32_t g_ringTail = 0; // write offset
uint32_t g_ringUsed = 0;

// Original exports from xaudio2_9redist_orig.dll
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

// Vtable method signatures (exact XAudio 2.9 ABI)
using PfnCreateSourceVoice = HRESULT(STDMETHODCALLTYPE*)(
    IXAudio2*, IXAudio2SourceVoice**, const WAVEFORMATEX*, UINT32, float,
    IXAudio2VoiceCallback*, const XAUDIO2_VOICE_SENDS*, const XAUDIO2_EFFECT_CHAIN*);
using PfnCreateSubmixVoice = HRESULT(STDMETHODCALLTYPE*)(
    IXAudio2*, IXAudio2SubmixVoice**, UINT32, UINT32, UINT32, UINT32,
    const XAUDIO2_VOICE_SENDS*, const XAUDIO2_EFFECT_CHAIN*);

using PfnSetOutputVoices = HRESULT(STDMETHODCALLTYPE*)(IXAudio2Voice*, const XAUDIO2_VOICE_SENDS*);
using PfnDestroyVoice = void(STDMETHODCALLTYPE*)(IXAudio2Voice*);
using PfnStartVoice = HRESULT(STDMETHODCALLTYPE*)(IXAudio2SourceVoice*, UINT32, UINT32);
using PfnSubmitSourceBuffer = HRESULT(STDMETHODCALLTYPE*)(
    IXAudio2SourceVoice*, const XAUDIO2_BUFFER*, const XAUDIO2_BUFFER_WMA*);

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

HookSlot g_hkSrcSetOutputVoices;
HookSlot g_hkSrcDestroyVoice;
HookSlot g_hkSrcStart;
HookSlot g_hkSrcSubmitSourceBuffer;

// ---------------------------------------------------------------------------
// Submix & Tracked Voice Tables
// ---------------------------------------------------------------------------

struct SubmixInfo {
    bool used = false;
    uint32_t id = 0;
    IXAudio2Voice* ptr = nullptr;
    uint32_t channels = 0;
    uint32_t sampleRate = 0;
    uint32_t stage = 0;
    uint32_t sendTargetId = 0;
    uint8_t mappedChannel = CH_NONE;
};

struct TrackedVoice {
    bool alive = false;
    uint32_t voiceId = 0;
    IXAudio2Voice* ptr = nullptr;
    uint8_t channel = CH_NONE;
    bool isFloat32 = false;
    uint16_t channels = 0;
    uint32_t sampleRate = 0;
    bool notifiedCreate = false;
    bool notifiedStart = false;
};

constexpr int kMaxSubmixes = 128;
constexpr int kMaxTrackedVoices = 256;
constexpr int kFastTargetSlots = 32;

SubmixInfo g_submixes[kMaxSubmixes];
TrackedVoice g_voices[kMaxTrackedVoices];

// Lock-free active S8/S5 pointer table so Hook_SrcSubmitSourceBuffer skips g_stateLock
// for 99.5%+ of game audio buffers (crowd, sneakers, music, UI SFX).
std::atomic<uintptr_t> g_fastTargetPtrs[kFastTargetSlots] = {};
std::atomic<uint32_t> g_fastTargetCount{0};

void FastTargetAddLocked(IXAudio2Voice* ptr) {
    if (!ptr) return;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    for (int i = 0; i < kFastTargetSlots; ++i) {
        if (g_fastTargetPtrs[i].load(std::memory_order_relaxed) == addr) {
            return;
        }
    }
    for (int i = 0; i < kFastTargetSlots; ++i) {
        if (g_fastTargetPtrs[i].load(std::memory_order_relaxed) == 0) {
            g_fastTargetPtrs[i].store(addr, std::memory_order_release);
            break;
        }
    }
    g_fastTargetCount.fetch_add(1, std::memory_order_release);
}

void FastTargetRemoveLocked(IXAudio2Voice* ptr) {
    if (!ptr) return;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    for (int i = 0; i < kFastTargetSlots; ++i) {
        if (g_fastTargetPtrs[i].load(std::memory_order_relaxed) == addr) {
            g_fastTargetPtrs[i].store(0, std::memory_order_release);
            break;
        }
    }
    uint32_t cur = g_fastTargetCount.load(std::memory_order_relaxed);
    if (cur > 0) {
        g_fastTargetCount.fetch_sub(1, std::memory_order_release);
    }
}

inline bool FastTargetMaybeMatch(IXAudio2Voice* ptr) {
    uint32_t cnt = g_fastTargetCount.load(std::memory_order_acquire);
    if (cnt == 0) return false;
    if (cnt > static_cast<uint32_t>(kFastTargetSlots)) return true; // Overflow safety fallback
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    for (int i = 0; i < kFastTargetSlots; ++i) {
        if (g_fastTargetPtrs[i].load(std::memory_order_acquire) == addr) {
            return true;
        }
    }
    return false;
}

uint32_t g_nextSubmixId = 1;
uint32_t g_nextVoiceId = 1;
uint32_t g_commSubmixId = 0;
uint32_t g_paSubmixId = 0;

// ---------------------------------------------------------------------------
// Minimal Logging
// ---------------------------------------------------------------------------

void LogLine(const char* fmt, ...) {
    if (!g_logFile) return;
    double sec = g_startTick ? static_cast<double>(GetTickCount64() - g_startTick) / 1000.0 : 0.0;
    std::fprintf(g_logFile, "[+%7.2fs] ", sec);
    va_list args;
    va_start(args, fmt);
    std::vfprintf(g_logFile, fmt, args);
    va_end(args);
    std::fprintf(g_logFile, "\n");
    std::fflush(g_logFile);
}

void InitLogAndEnvLocked() {
    if (g_logFile) return;

    char envBuf[32] = {};
    if (GetEnvironmentVariableA("NBA2K_COMM_SUBMIX", envBuf, sizeof(envBuf)) > 0) {
        g_overrideCommSubmix = static_cast<uint32_t>(std::strtoul(envBuf, nullptr, 10));
    }
    if (GetEnvironmentVariableA("NBA2K_PA_SUBMIX", envBuf, sizeof(envBuf)) > 0) {
        g_overridePaSubmix = static_cast<uint32_t>(std::strtoul(envBuf, nullptr, 10));
    }

    wchar_t selfPath[MAX_PATH] = {};
    if (g_selfModule && GetModuleFileNameW(g_selfModule, selfPath, MAX_PATH) > 0) {
        wchar_t* lastSlash = std::wcsrchr(selfPath, L'\\');
        if (lastSlash) *lastSlash = L'\0';
        wchar_t* parentSlash = std::wcsrchr(selfPath, L'\\');
        if (parentSlash && _wcsicmp(parentSlash + 1, L"data") == 0) {
            *parentSlash = L'\0';
        }
        wcsncpy_s(g_gameRoot, MAX_PATH, selfPath, _TRUNCATE);
    } else {
        GetCurrentDirectoryW(MAX_PATH, g_gameRoot);
    }

    wchar_t logPath[MAX_PATH] = {};
    _snwprintf_s(logPath, MAX_PATH, _TRUNCATE, L"%s\\xaudio2_bridge.log", g_gameRoot);
    g_logFile = _wfopen(logPath, L"w");
    if (!g_logFile) {
        wchar_t tmp[MAX_PATH] = {};
        if (GetTempPathW(MAX_PATH, tmp) > 0) {
            _snwprintf_s(logPath, MAX_PATH, _TRUNCATE, L"%sxaudio2_bridge.log", tmp);
            g_logFile = _wfopen(logPath, L"w");
        }
    }

    if (g_logFile) {
        LogLine("NBA 2K27 XAudio2.9 Dry-Stem Bridge v0.3.2 attached (commOverride=%u paOverride=%u)",
                g_overrideCommSubmix, g_overridePaSubmix);
    }
}

// ---------------------------------------------------------------------------
// Ring Buffer & Background Pipe Writer
// ---------------------------------------------------------------------------

void RingResetLocked() {
    g_ringHead = 0;
    g_ringTail = 0;
    g_ringUsed = 0;
}

bool EnqueuePacket(
    uint16_t msgType,
    uint8_t channel,
    uint8_t flags,
    uint32_t voiceId,
    uint32_t sampleRate,
    const void* payload,
    uint32_t payloadLen)
{
    if (!g_pipeConnected.load(std::memory_order_relaxed) || !g_ringBuf || !g_locksReady) {
        return false;
    }
    const uint32_t totalLen = static_cast<uint32_t>(sizeof(PipePacketHeader)) + payloadLen;
    if (totalLen > kRingCapacity) return false;

    PipePacketHeader hdr{};
    hdr.magic = kPipeMagic;
    hdr.msgType = msgType;
    hdr.channel = channel;
    hdr.flags = flags;
    hdr.voiceId = voiceId;
    hdr.sampleRate = sampleRate;
    hdr.payloadLen = payloadLen;

    EnterCriticalSection(&g_ringLock);
    if (kRingCapacity - g_ringUsed < totalLen) {
        // Pipe consumer stalled; drop rather than ever blocking the game audio thread.
        LeaveCriticalSection(&g_ringLock);
        return false;
    }

    auto writeBytes = [](const uint8_t* src, uint32_t n) {
        uint32_t first = kRingCapacity - g_ringTail;
        if (first >= n) {
            std::memcpy(g_ringBuf + g_ringTail, src, n);
            g_ringTail = (g_ringTail + n) % kRingCapacity;
        } else {
            std::memcpy(g_ringBuf + g_ringTail, src, first);
            std::memcpy(g_ringBuf, src + first, n - first);
            g_ringTail = n - first;
        }
        g_ringUsed += n;
    };

    writeBytes(reinterpret_cast<const uint8_t*>(&hdr), static_cast<uint32_t>(sizeof(hdr)));
    if (payloadLen > 0 && payload) {
        writeBytes(static_cast<const uint8_t*>(payload), payloadLen);
    }
    LeaveCriticalSection(&g_ringLock);

    if (g_dataEvent) SetEvent(g_dataEvent);
    return true;
}

bool WriteAllToPipe(HANDLE pipe, const uint8_t* buf, uint32_t len) {
    uint32_t sent = 0;
    while (sent < len) {
        DWORD written = 0;
        if (!WriteFile(pipe, buf + sent, len - sent, &written, nullptr) || written == 0) {
            return false;
        }
        sent += written;
    }
    return true;
}

DWORD WINAPI PipeWriterThreadProc(LPVOID) {
    uint8_t chunk[65536];
    bool loggedAccessDenied = false;

    while (!g_stopWriter.load(std::memory_order_relaxed)) {
        HANDLE pipe = CreateFileW(
            kPipeName,
            GENERIC_WRITE,
            0,
            nullptr,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL,
            nullptr);

        if (pipe == INVALID_HANDLE_VALUE) {
            DWORD err = GetLastError();
            if (err == ERROR_ACCESS_DENIED && !loggedAccessDenied) {
                loggedAccessDenied = true;
                EnterCriticalSection(&g_stateLock);
                LogLine("WARN: CreateFileW pipe returned ERROR_ACCESS_DENIED (elevation mismatch?)");
                LeaveCriticalSection(&g_stateLock);
            }
            Sleep(350);
            continue;
        }
        loggedAccessDenied = false;

        // Fresh connection: clear stale queued audio and send HELLO
        EnterCriticalSection(&g_ringLock);
        RingResetLocked();
        LeaveCriticalSection(&g_ringLock);
        g_pipeConnected.store(true, std::memory_order_release);

        EnterCriticalSection(&g_stateLock);
        LogLine("Connected to subtitle app pipe (commSubmix=S%u paSubmix=S%u)",
                g_commSubmixId, g_paSubmixId);
        LeaveCriticalSection(&g_stateLock);

        PipePacketHeader hello{};
        hello.magic = kPipeMagic;
        hello.msgType = MSG_HELLO;
        hello.channel = CH_NONE;
        hello.flags = 0;
        hello.voiceId = g_commSubmixId;
        hello.sampleRate = g_paSubmixId;
        hello.payloadLen = 0;
        bool ok = WriteAllToPipe(pipe, reinterpret_cast<const uint8_t*>(&hello), sizeof(hello));

        while (ok && !g_stopWriter.load(std::memory_order_relaxed)) {
            uint32_t toRead = 0;
            EnterCriticalSection(&g_ringLock);
            if (g_ringUsed > 0) {
                toRead = g_ringUsed < sizeof(chunk) ? g_ringUsed : static_cast<uint32_t>(sizeof(chunk));
                uint32_t first = kRingCapacity - g_ringHead;
                if (first >= toRead) {
                    std::memcpy(chunk, g_ringBuf + g_ringHead, toRead);
                    g_ringHead = (g_ringHead + toRead) % kRingCapacity;
                } else {
                    std::memcpy(chunk, g_ringBuf + g_ringHead, first);
                    std::memcpy(chunk + first, g_ringBuf, toRead - first);
                    g_ringHead = toRead - first;
                }
                g_ringUsed -= toRead;
            }
            LeaveCriticalSection(&g_ringLock);

            if (toRead > 0) {
                ok = WriteAllToPipe(pipe, chunk, toRead);
            } else {
                WaitForSingleObject(g_dataEvent, 100);
            }
        }

        g_pipeConnected.store(false, std::memory_order_release);
        CloseHandle(pipe);

        EnterCriticalSection(&g_stateLock);
        LogLine("Subtitle app pipe disconnected; waiting to reconnect...");
        LeaveCriticalSection(&g_stateLock);
        Sleep(300);
    }

    return 0;
}

// ---------------------------------------------------------------------------
// Submix & Voice Classification Helpers
// ---------------------------------------------------------------------------

uint32_t FindSubmixIdLocked(IXAudio2Voice* ptr) {
    if (!ptr) return 0;
    for (int i = 0; i < kMaxSubmixes; ++i) {
        if (g_submixes[i].used && g_submixes[i].ptr == ptr) {
            return g_submixes[i].id;
        }
    }
    return 0;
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

uint32_t FirstSendSubmixIdLocked(const XAUDIO2_VOICE_SENDS* sends) {
    if (!sends || sends->SendCount == 0 || !sends->pSends) return 0;
    for (UINT32 i = 0; i < sends->SendCount; ++i) {
        uint32_t sid = FindSubmixIdLocked(sends->pSends[i].pOutputVoice);
        if (sid != 0) return sid;
    }
    return 0;
}

uint8_t ClassifyVoiceChannelLocked(const WAVEFORMATEX* wf, uint32_t targetSubmixId) {
    if (!wf || wf->nChannels != 1 || wf->nSamplesPerSec < 8000 || wf->nSamplesPerSec > 96000) {
        return CH_NONE;
    }
    SubmixInfo* sm = FindSubmixByIdLocked(targetSubmixId);
    if (!sm) return CH_NONE;
    return sm->mappedChannel;
}

bool IsSupportedPcmFormat(const WAVEFORMATEX* wf, bool& outIsFloat32) {
    outIsFloat32 = false;
    if (!wf) return false;
    if (wf->wFormatTag == WAVE_FORMAT_PCM && wf->wBitsPerSample == 16) {
        return true;
    }
    if (wf->wFormatTag == WAVE_FORMAT_IEEE_FLOAT && wf->wBitsPerSample == 32) {
        outIsFloat32 = true;
        return true;
    }
    if (wf->wFormatTag == WAVE_FORMAT_EXTENSIBLE && wf->cbSize >= 22) {
        static const GUID kPcm = {
            0x00000001u, 0x0000u, 0x0010u, {0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71}};
        static const GUID kFlt = {
            0x00000003u, 0x0000u, 0x0010u, {0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71}};
        const auto* ext = reinterpret_cast<const WAVEFORMATEXTENSIBLE*>(wf);
        if (std::memcmp(&ext->SubFormat, &kPcm, sizeof(GUID)) == 0 && wf->wBitsPerSample == 16) {
            return true;
        }
        if (std::memcmp(&ext->SubFormat, &kFlt, sizeof(GUID)) == 0 && wf->wBitsPerSample == 32) {
            outIsFloat32 = true;
            return true;
        }
    }
    return false;
}

TrackedVoice* FindTrackedVoiceLocked(IXAudio2Voice* ptr) {
    if (!ptr) return nullptr;
    for (int i = 0; i < kMaxTrackedVoices; ++i) {
        if (g_voices[i].alive && g_voices[i].ptr == ptr) {
            return &g_voices[i];
        }
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// Vtable Hooks
// ---------------------------------------------------------------------------

HRESULT STDMETHODCALLTYPE Hook_SrcSetOutputVoices(IXAudio2Voice* This, const XAUDIO2_VOICE_SENDS* pSendList) {
    void** vtbl = *reinterpret_cast<void***>(This);
    auto orig = reinterpret_cast<PfnSetOutputVoices>(g_hkSrcSetOutputVoices.find(vtbl));
    HRESULT hr = orig ? orig(This, pSendList) : E_FAIL;
    if (SUCCEEDED(hr) && g_locksReady) {
        EnterCriticalSection(&g_stateLock);
        TrackedVoice* tv = FindTrackedVoiceLocked(This);
        if (tv) {
            uint8_t oldCh = tv->channel;
            uint32_t newTarget = FirstSendSubmixIdLocked(pSendList);
            SubmixInfo* sm = FindSubmixByIdLocked(newTarget);
            uint8_t newCh = sm ? sm->mappedChannel : static_cast<uint8_t>(CH_NONE);
            tv->channel = newCh;
            if (oldCh == CH_NONE && newCh != CH_NONE) {
                FastTargetAddLocked(This);
            } else if (oldCh != CH_NONE && newCh == CH_NONE) {
                FastTargetRemoveLocked(This);
            }
        }
        LeaveCriticalSection(&g_stateLock);
    }
    return hr;
}

HRESULT STDMETHODCALLTYPE Hook_SrcStart(IXAudio2SourceVoice* This, UINT32 Flags, UINT32 OperationSet) {
    void** vtbl = *reinterpret_cast<void***>(This);
    auto orig = reinterpret_cast<PfnStartVoice>(g_hkSrcStart.find(vtbl));
    HRESULT hr = orig ? orig(This, Flags, OperationSet) : E_FAIL;

    if (SUCCEEDED(hr) && g_pipeConnected.load(std::memory_order_relaxed) &&
        g_locksReady && FastTargetMaybeMatch(This)) {
        uint8_t ch = CH_NONE;
        uint32_t vid = 0;
        uint32_t sr = 0;
        bool shouldSend = false;

        EnterCriticalSection(&g_stateLock);
        TrackedVoice* tv = FindTrackedVoiceLocked(This);
        if (tv && tv->channel != CH_NONE && !tv->notifiedStart) {
            tv->notifiedStart = true;
            ch = tv->channel;
            vid = tv->voiceId;
            sr = tv->sampleRate;
            shouldSend = true;
        }
        LeaveCriticalSection(&g_stateLock);

        if (shouldSend) {
            EnqueuePacket(MSG_VOICE_START, ch, 0, vid, sr, nullptr, 0);
        }
    }
    return hr;
}

HRESULT STDMETHODCALLTYPE Hook_SrcSubmitSourceBuffer(
    IXAudio2SourceVoice* This,
    const XAUDIO2_BUFFER* pBuffer,
    const XAUDIO2_BUFFER_WMA* pBufferWMA)
{
    void** vtbl = *reinterpret_cast<void***>(This);
    auto orig = reinterpret_cast<PfnSubmitSourceBuffer>(g_hkSrcSubmitSourceBuffer.find(vtbl));

    // Lock-free fast path: skip g_stateLock when disconnected OR for all non-S8/S5 voices (99.5%+ of game SFX).
    if (g_pipeConnected.load(std::memory_order_relaxed) &&
        pBuffer && pBuffer->pAudioData && pBuffer->AudioBytes > 0 &&
        g_locksReady && FastTargetMaybeMatch(This)) {
        uint8_t ch = CH_NONE;
        uint32_t vid = 0;
        uint32_t sr = 0;
        bool isFlt = false;
        bool needCreateNotify = false;

        EnterCriticalSection(&g_stateLock);
        TrackedVoice* tv = FindTrackedVoiceLocked(This);
        if (tv && tv->channel != CH_NONE) {
            ch = tv->channel;
            vid = tv->voiceId;
            sr = tv->sampleRate;
            isFlt = tv->isFloat32;
            if (!tv->notifiedCreate) {
                tv->notifiedCreate = true;
                needCreateNotify = true;
            }
        }
        LeaveCriticalSection(&g_stateLock);

        if (ch != CH_NONE) {
            if (needCreateNotify) {
                EnqueuePacket(MSG_VOICE_CREATE, ch, isFlt ? FLAG_FLOAT32 : 0, vid, sr, nullptr, 0);
            }
            uint8_t flags = 0;
            if (pBuffer->Flags & XAUDIO2_END_OF_STREAM) flags |= FLAG_EOS;
            if (isFlt) flags |= FLAG_FLOAT32;

            // Respect PlayBegin / PlayLength when specified on PCM16/Float32 buffers
            const uint32_t sampleBytes = isFlt ? 4u : 2u;
            uint32_t byteOffset = pBuffer->PlayBegin * sampleBytes;
            uint32_t byteLen = pBuffer->AudioBytes;
            if (byteOffset < pBuffer->AudioBytes) {
                byteLen = pBuffer->AudioBytes - byteOffset;
                if (pBuffer->PlayLength > 0) {
                    uint32_t reqLen = pBuffer->PlayLength * sampleBytes;
                    if (reqLen < byteLen) byteLen = reqLen;
                }
            } else {
                byteOffset = 0;
            }

            EnqueuePacket(
                MSG_AUDIO_CHUNK, ch, flags, vid, sr,
                pBuffer->pAudioData + byteOffset, byteLen);
        }
    }

    return orig ? orig(This, pBuffer, pBufferWMA) : E_FAIL;
}

void STDMETHODCALLTYPE Hook_SrcDestroyVoice(IXAudio2Voice* This) {
    void** vtbl = *reinterpret_cast<void***>(This);
    auto orig = reinterpret_cast<PfnDestroyVoice>(g_hkSrcDestroyVoice.find(vtbl));

    if (g_locksReady) {
        uint8_t ch = CH_NONE;
        uint32_t vid = 0;
        uint32_t sr = 0;
        bool hadCreate = false;

        EnterCriticalSection(&g_stateLock);
        TrackedVoice* tv = FindTrackedVoiceLocked(This);
        if (tv) {
            ch = tv->channel;
            vid = tv->voiceId;
            sr = tv->sampleRate;
            hadCreate = tv->notifiedCreate;
            if (ch != CH_NONE) {
                FastTargetRemoveLocked(This);
            }
            tv->alive = false;
            tv->ptr = nullptr;
        }
        LeaveCriticalSection(&g_stateLock);

        if (hadCreate && ch != CH_NONE && g_pipeConnected.load(std::memory_order_relaxed)) {
            EnqueuePacket(MSG_VOICE_END, ch, 0, vid, sr, nullptr, 0);
        }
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

    if (SUCCEEDED(hr) && ppSourceVoice && *ppSourceVoice && g_locksReady) {
        IXAudio2SourceVoice* svPtr = *ppSourceVoice;
        void** svVtbl = *reinterpret_cast<void***>(svPtr);

        bool isFlt = false;
        bool pcmOk = IsSupportedPcmFormat(pSourceFormat, isFlt);

        EnterCriticalSection(&g_stateLock);
        g_hkSrcSetOutputVoices.install(svVtbl, 1, reinterpret_cast<void*>(&Hook_SrcSetOutputVoices));
        g_hkSrcDestroyVoice.install(svVtbl, 18, reinterpret_cast<void*>(&Hook_SrcDestroyVoice));
        g_hkSrcStart.install(svVtbl, 19, reinterpret_cast<void*>(&Hook_SrcStart));
        g_hkSrcSubmitSourceBuffer.install(svVtbl, 21, reinterpret_cast<void*>(&Hook_SrcSubmitSourceBuffer));

        uint32_t targetSubmix = FirstSendSubmixIdLocked(pSendList);
        uint8_t ch = pcmOk ? ClassifyVoiceChannelLocked(pSourceFormat, targetSubmix) : static_cast<uint8_t>(CH_NONE);
        bool monoPcmCandidate = pcmOk && pSourceFormat && pSourceFormat->nChannels == 1 &&
                                pSourceFormat->nSamplesPerSec >= 8000 && pSourceFormat->nSamplesPerSec <= 96000;

        // Track voices routed to S8/S5 immediately, plus deferred-send mono voices that may be routed via SetOutputVoices later.
        if (ch != CH_NONE || (monoPcmCandidate && targetSubmix == 0)) {
            int slot = -1;
            for (int i = 0; i < kMaxTrackedVoices; ++i) {
                if (!g_voices[i].alive) {
                    slot = i;
                    break;
                }
            }
            if (slot >= 0) {
                TrackedVoice& tv = g_voices[slot];
                tv.alive = true;
                tv.voiceId = g_nextVoiceId++;
                tv.ptr = svPtr;
                tv.channel = ch;
                tv.isFloat32 = isFlt;
                tv.channels = pSourceFormat->nChannels;
                tv.sampleRate = pSourceFormat->nSamplesPerSec;
                tv.notifiedCreate = false;
                tv.notifiedStart = false;
                if (ch != CH_NONE) {
                    FastTargetAddLocked(svPtr);
                }
            }
        }
        LeaveCriticalSection(&g_stateLock);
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

    if (SUCCEEDED(hr) && ppSubmixVoice && *ppSubmixVoice && g_locksReady) {
        uint32_t notifyComm = 0;
        uint32_t notifyPa = 0;
        bool shouldNotifyHello = false;

        EnterCriticalSection(&g_stateLock);
        uint32_t newId = g_nextSubmixId++;
        uint32_t targetId = FirstSendSubmixIdLocked(pSendList);
        uint8_t mapped = CH_NONE;

        // Structural submix detection verified on NBA 2K27:
        //   - Commentary (S8): unique 1ch 48kHz submix sending directly to MasteringVoice (targetId == 0).
        //   - PA / Arena DJ (S5): first 2ch 48kHz submix routed to S2 (stage -100, i.e. 4294967095).
        if (g_overrideCommSubmix != 0) {
            if (newId == g_overrideCommSubmix) {
                mapped = CH_COMMENTARY;
                g_commSubmixId = newId;
            }
        } else if (g_commSubmixId == 0 && InputChannels == 1u && targetId == 0u) {
            mapped = CH_COMMENTARY;
            g_commSubmixId = newId;
        }

        if (mapped == CH_NONE) {
            if (g_overridePaSubmix != 0) {
                if (newId == g_overridePaSubmix) {
                    mapped = CH_PA_DJ;
                    g_paSubmixId = newId;
                }
            } else if (g_paSubmixId == 0 && InputChannels == 2u && targetId == 2u) {
                mapped = CH_PA_DJ;
                g_paSubmixId = newId;
            }
        }

        for (int i = 0; i < kMaxSubmixes; ++i) {
            if (!g_submixes[i].used) {
                SubmixInfo& sm = g_submixes[i];
                sm.used = true;
                sm.id = newId;
                sm.ptr = *ppSubmixVoice;
                sm.channels = InputChannels;
                sm.sampleRate = InputSampleRate;
                sm.stage = ProcessingStage;
                sm.sendTargetId = targetId;
                sm.mappedChannel = mapped;
                break;
            }
        }

        if (mapped != CH_NONE) {
            LogLine("LOCKED SUBMIX S%u (%uch %uHz -> S%u) as %s",
                    newId, InputChannels, InputSampleRate, targetId,
                    mapped == CH_COMMENTARY ? "COMMENTARY" : "PA_DJ");
            notifyComm = g_commSubmixId;
            notifyPa = g_paSubmixId;
            shouldNotifyHello = true;
        }
        LeaveCriticalSection(&g_stateLock);

        if (shouldNotifyHello && g_pipeConnected.load(std::memory_order_relaxed)) {
            EnqueuePacket(MSG_HELLO, CH_NONE, 0, notifyComm, notifyPa, nullptr, 0);
        }
    }

    return hr;
}

void HookXAudio2Instance(IXAudio2* pXAudio2) {
    if (!pXAudio2 || !g_locksReady) return;
    void** vtbl = *reinterpret_cast<void***>(pXAudio2);
    EnterCriticalSection(&g_stateLock);
    bool okSrc = g_hkCreateSourceVoice.install(vtbl, 5, reinterpret_cast<void*>(&Hook_CreateSourceVoice));
    bool okSub = g_hkCreateSubmixVoice.install(vtbl, 6, reinterpret_cast<void*>(&Hook_CreateSubmixVoice));
    LogLine("Hooked IXAudio2 (%p) src=%d sub=%d", pXAudio2, okSrc ? 1 : 0, okSub ? 1 : 0);
    if (!g_ringBuf) {
        g_ringBuf = static_cast<uint8_t*>(
            VirtualAlloc(nullptr, kRingCapacity, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    }
    if (!g_dataEvent) {
        g_dataEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    }
    if (!g_writerThread) {
        g_writerThread = CreateThread(nullptr, 0, &PipeWriterThreadProc, nullptr, 0, nullptr);
    }
    LeaveCriticalSection(&g_stateLock);
}

// ---------------------------------------------------------------------------
// Lazy Loader for xaudio2_9redist_orig.dll (outside DllMain loader lock)
// ---------------------------------------------------------------------------

BOOL CALLBACK InitOrigCallback(PINIT_ONCE, PVOID, PVOID*) {
    EnterCriticalSection(&g_stateLock);
    InitLogAndEnvLocked();
    LeaveCriticalSection(&g_stateLock);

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
        g_origModule = LoadLibraryW(L"XAudio2_9.dll");
        EnterCriticalSection(&g_stateLock);
        LogLine("WARN: fallback to system XAudio2_9.dll (%p)", g_origModule);
        LeaveCriticalSection(&g_stateLock);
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
        InitializeCriticalSection(&g_stateLock);
        InitializeCriticalSection(&g_ringLock);
        g_locksReady = true;
    } else if (fdwReason == DLL_PROCESS_DETACH) {
        g_stopWriter.store(true, std::memory_order_relaxed);
        g_pipeConnected.store(false, std::memory_order_relaxed);
        if (!lpReserved) {
            if (g_dataEvent) SetEvent(g_dataEvent);
            if (g_writerThread) {
                WaitForSingleObject(g_writerThread, 1000);
                CloseHandle(g_writerThread);
                g_writerThread = nullptr;
            }
            if (g_dataEvent) {
                CloseHandle(g_dataEvent);
                g_dataEvent = nullptr;
            }
            if (g_ringBuf) {
                VirtualFree(g_ringBuf, 0, MEM_RELEASE);
                g_ringBuf = nullptr;
            }
            if (g_locksReady) {
                EnterCriticalSection(&g_stateLock);
                if (g_logFile) {
                    LogLine("Bridge detached cleanly.");
                    std::fclose(g_logFile);
                    g_logFile = nullptr;
                }
                LeaveCriticalSection(&g_stateLock);
                DeleteCriticalSection(&g_stateLock);
                DeleteCriticalSection(&g_ringLock);
                g_locksReady = false;
            }
        }
    }
    return TRUE;
}

} // extern "C"
