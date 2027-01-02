r"""Phase 2 XAudio2.9 Dry-Stem Named Pipe Server & Zero-Noise Commentary/PA Processor.

Receives clean, crowd-free mono PCM stems streamed from
`tools/xaudio2_bridge/xaudio2_9redist.dll` over `\\.\pipe\nba2k27_commentary_pcm`:
  - Channel 1 (S8): Broadcast Commentary -> primary bottom HUD lane
  - Channel 2 (S5): Arena PA / DJ        -> secondary upper HUD lane

Because NBA 2K27 pre-buffers ~2.3-2.6 seconds of clean mono PCM ahead of playback
on every S8/S5 SourceVoice, short/mid lines arrive completely within ~30 ms of
creation:
  - Repeat lines hit local SQLite `DryStemCache` in <1 ms (instant 0ms lookup!)
  - First-time lines run Parakeet TDT + local Qwen2.5 on 100% noise-free mono
    audio (~220 ms total -> subtitle appears BEFORE the commentator finishes!)
    and automatically populate `DryStemCache` for future games.
  - Long commentary stories (>3.2 s) stream-split at natural dry-stem energy
    troughs so the player never waits for a 17-second monologue to end.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import queue
import struct
import sys
import threading
import time
from typing import Callable

import numpy as np

from ..audio.vad_asr import (
    VAD_WINDOW_SAMPLES,
    OfflineAsrProtocol,
    find_quiet_cut_index,
    is_valid_speech_text,
)
from ..cache.dry_stem_cache import DryStemCache, compute_dry_stem_hashes
from ..config import AudioConfig
from ..glossary import NbaGlossary
from ..translate.translator import (
    TextTranslatorProtocol,
    estimate_display_seconds,
    has_english_leak,
    has_prompt_leak,
    lookup_deterministic_translation,
)
from ..types import (
    LatencyMetrics,
    ProviderKind,
    StatusCallback,
    SubtitleCallback,
    SubtitleChannel,
    SubtitleEvent,
)

PIPE_MAGIC = 0x324B324E  # 'N2K2' little-endian
HEADER_STRUCT = struct.Struct("<IHBBIII")
HEADER_SIZE = HEADER_STRUCT.size  # 20 bytes

MSG_HELLO = 1
MSG_VOICE_CREATE = 2
MSG_VOICE_START = 3
MSG_AUDIO_CHUNK = 4
MSG_VOICE_END = 5

CH_COMMENTARY = 1
CH_PA_DJ = 2

FLAG_EOS = 0x01
FLAG_FLOAT32 = 0x02

TARGET_SR = 16000
MIN_CLIP_SAMPLES_16K = int(TARGET_SR * 0.16)      # 160 ms (keeps short PA/DJ & crisp calls)
# NBA 2K27 uses an 8-slot ring buffer per SourceVoice (8 x 340 ms = 2.714 s):
# - Clips <= 2.55 s finish submitting in < 50 ms -> flush fast after 160 ms idle.
# - Streaming clips > 2.71 s refill one 340 ms chunk every 340 ms -> wait 650 ms idle.
SHORT_IDLE_FLUSH_SECONDS = 0.16
STREAM_IDLE_FLUSH_SECONDS = 0.65
STREAM_PREBUFFER_THRESHOLD_SAMPLES = int(TARGET_SR * 2.55)
# Natural dry-stem sentence splitting:
# - Once >= 2.4 s accumulated, split cleanly ONLY if a genuine >= 160 ms dry silence pause
#   occurs (true period / breath break), leaving intact sentences up to 5.2 s uncut.
# - Hard cap at 5.2 s falls back to quietest word-gap trough in the last ~1.8 s.
NATURAL_PAUSE_SPLIT_MIN_SAMPLES = int(TARGET_SR * 2.4)
NATURAL_PAUSE_MIN_PREFIX_FRAMES = 56              # ~1.79 s minimum first clause
NATURAL_PAUSE_MIN_TAIL_FRAMES = 8                 # ~0.26 s confirming speech resumed after pause
NATURAL_PAUSE_MIN_RUN_FRAMES = 5                  # >= 160 ms true dry silence
NATURAL_PAUSE_RMS_THRESHOLD = 0.018               # ~-35 dBFS on noise-free dry stem
STREAM_SPLIT_SAMPLES_16K = int(TARGET_SR * 5.2)   # Hard cap for non-stop monologues
STREAM_LOOKBACK_WINDOWS = 56                      # ~1.80 s trough search window on hard cap
STREAM_OVERLAP_SAMPLES = int(TARGET_SR * 0.064)   # 64 ms boundary safety overlap
MAX_PAYLOAD_BYTES = 2 * 1024 * 1024               # 2 MB sanity cap per packet


def wire_channel_to_subtitle_channel(wire_ch: int) -> SubtitleChannel | None:
    if wire_ch == CH_COMMENTARY:
        return SubtitleChannel.COMMENTARY
    if wire_ch == CH_PA_DJ:
        return SubtitleChannel.PA_DJ
    return None


def decode_pcm_chunk(payload: bytes, is_float32: bool) -> np.ndarray:
    """Convert raw PCM16 or IEEE Float32 little-endian mono bytes to float32 [-1, 1]."""
    if not payload:
        return np.empty(0, dtype=np.float32)
    if is_float32:
        n = (len(payload) // 4) * 4
        if n == 0:
            return np.empty(0, dtype=np.float32)
        arr = np.frombuffer(payload[:n], dtype="<f4").astype(np.float32, copy=True)
        return np.clip(arr, -1.0, 1.0)
    n = (len(payload) // 2) * 2
    if n == 0:
        return np.empty(0, dtype=np.float32)
    return np.frombuffer(payload[:n], dtype="<i2").astype(np.float32) / 32768.0


def resample_mono_to_16k(
    samples: np.ndarray,
    src_rate: int,
    leftover: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast phase-continuous mono resampler to 16 kHz.

    For 48 kHz (100% of NBA 2K27 S8/S5 voices), uses exact 3:1 box-average
    decimation and carries `len % 3` leftover samples into the next chunk.
    """
    if leftover is not None and leftover.size > 0:
        samples = np.concatenate([leftover, samples])
    if samples.size == 0 or src_rate <= 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    if src_rate == TARGET_SR:
        return samples.astype(np.float32, copy=False), np.empty(0, dtype=np.float32)
    if src_rate == 48000:
        n3 = (samples.size // 3) * 3
        rem = samples[n3:].copy() if n3 < samples.size else np.empty(0, dtype=np.float32)
        if n3 == 0:
            return np.empty(0, dtype=np.float32), rem
        out = samples[:n3].reshape(-1, 3).mean(axis=1, dtype=np.float32)
        return out, rem
    ratio = TARGET_SR / float(src_rate)
    out_len = max(1, int(round(samples.size * ratio)))
    src_idx = np.linspace(0.0, max(0, samples.size - 1), num=out_len, dtype=np.float64)
    out = np.interp(src_idx, np.arange(samples.size, dtype=np.float64), samples).astype(np.float32)
    return out, np.empty(0, dtype=np.float32)


def pack_pipe_packet(
    msg_type: int,
    channel: int,
    flags: int,
    voice_id: int,
    sample_rate: int,
    payload: bytes = b"",
) -> bytes:
    """Serialize a wire packet matching `PipePacketHeader` in xaudio2_bridge.cpp."""
    return HEADER_STRUCT.pack(
        PIPE_MAGIC,
        msg_type,
        channel,
        flags,
        voice_id,
        sample_rate,
        len(payload),
    ) + payload


@dataclass
class _VoiceState:
    voice_id: int
    channel: SubtitleChannel
    sample_rate: int
    created_at: float
    last_chunk_at: float
    started: bool = False
    ended: bool = False
    streamed_any: bool = False
    chunks_16k: list[np.ndarray] = field(default_factory=list)
    total_samples_16k: int = 0
    leftover_src: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))


@dataclass(order=True)
class _DryStemJob:
    priority: int
    seq: int
    voice_id: int = field(compare=False)
    channel: SubtitleChannel = field(compare=False)
    samples_16k: np.ndarray = field(compare=False)
    is_stream_slice: bool = field(compare=False)
    submitted_at: float = field(compare=False)
    enqueued_mono: float = field(compare=False, default_factory=time.monotonic)


class DryStemSessionProcessor:
    """Platform-independent Phase 2 dry-stem engine (drives cache + Parakeet + LLM)."""

    def __init__(
        self,
        audio_config: AudioConfig,
        recognizer: OfflineAsrProtocol,
        translator: TextTranslatorProtocol,
        glossary: NbaGlossary,
        cache: DryStemCache | None = None,
        stale_drop_ms: int = 4000,
        max_queue_size: int = 8,
    ) -> None:
        self.audio_config = audio_config
        self.recognizer = recognizer
        self.translator = translator
        self.glossary = glossary
        self.cache = cache
        self.stale_drop_ms = max(0, int(stale_drop_ms))
        self.max_queue_size = max(2, int(max_queue_size))

        self._lock = threading.Lock()
        self._voices: dict[int, _VoiceState] = {}
        self._queue_cond = threading.Condition()
        self._pending_jobs: list[_DryStemJob] = []
        self._queue_closed = False
        self.dropped_stale = 0
        self.dropped_overflow = 0
        self._seq = 0
        self._utterance_id = 100000  # Distinct ID range from Phase 1 WASAPI utterances
        self._on_subtitle: SubtitleCallback | None = None
        self._on_status: StatusCallback | None = None
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._ticker_thread: threading.Thread | None = None

    def start(
        self,
        on_subtitle: SubtitleCallback,
        on_status: StatusCallback | None = None,
    ) -> None:
        if self._worker_thread is not None:
            return
        self._on_subtitle = on_subtitle
        self._on_status = on_status
        self._stop_event.clear()
        with self._queue_cond:
            self._queue_closed = False
        self._worker_thread = threading.Thread(
            target=self._worker_loop, name="xaudio2-dry-worker", daemon=True
        )
        self._ticker_thread = threading.Thread(
            target=self._ticker_loop, name="xaudio2-dry-ticker", daemon=True
        )
        self._worker_thread.start()
        self._ticker_thread.start()

    def stop(self, drain: bool = False) -> None:
        self._stop_event.set()
        self.flush_all(now=time.monotonic() + 10.0)
        with self._queue_cond:
            if not drain:
                self._pending_jobs.clear()
            self._queue_closed = True
            self._queue_cond.notify_all()
        if self._ticker_thread is not None:
            self._ticker_thread.join(timeout=1.5)
            self._ticker_thread = None
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=5.0 if drain else 2.0)
            self._worker_thread = None

    def reset_session(self) -> None:
        """Clear partial voice buffers when a game session disconnects."""
        with self._lock:
            self._voices.clear()

    def handle_packet(
        self,
        msg_type: int,
        wire_channel: int,
        flags: int,
        voice_id: int,
        sample_rate: int,
        payload: bytes,
        now: float | None = None,
    ) -> None:
        ts = time.monotonic() if now is None else now
        if msg_type == MSG_HELLO:
            if self._on_status:
                cache_n = self.cache.count() if self.cache is not None else 0
                if voice_id == 0 and sample_rate == 0:
                    self._on_status(
                        f"已直连 NBA 2K27 XAudio2 桥接（等待游戏加载混音通道，本地缓存 {cache_n} 条）"
                    )
                else:
                    self._on_status(
                        f"已直连 NBA 2K27 XAudio2 干声（解说 S{voice_id} + DJ S{sample_rate}，本地缓存 {cache_n} 条）"
                    )
            return

        channel = wire_channel_to_subtitle_channel(wire_channel)
        if channel is None:
            return
        if channel == SubtitleChannel.PA_DJ and not self.audio_config.enable_pa_channel:
            return

        with self._lock:
            if msg_type == MSG_VOICE_CREATE:
                self._voices[voice_id] = _VoiceState(
                    voice_id=voice_id,
                    channel=channel,
                    sample_rate=sample_rate or 48000,
                    created_at=ts,
                    last_chunk_at=ts,
                )
                return

            if msg_type == MSG_VOICE_START:
                st = self._voices.get(voice_id)
                if st is None:
                    st = _VoiceState(
                        voice_id=voice_id,
                        channel=channel,
                        sample_rate=sample_rate or 48000,
                        created_at=ts,
                        last_chunk_at=ts,
                        started=True,
                    )
                    self._voices[voice_id] = st
                else:
                    st.started = True
                return

            if msg_type == MSG_AUDIO_CHUNK:
                st = self._voices.get(voice_id)
                if st is None:
                    st = _VoiceState(
                        voice_id=voice_id,
                        channel=channel,
                        sample_rate=sample_rate or 48000,
                        created_at=ts,
                        last_chunk_at=ts,
                    )
                    self._voices[voice_id] = st

                is_flt = bool(flags & FLAG_FLOAT32)
                pcm = decode_pcm_chunk(payload, is_float32=is_flt)
                pcm_16k, rem = resample_mono_to_16k(pcm, st.sample_rate, st.leftover_src)
                st.leftover_src = rem
                st.last_chunk_at = ts
                if pcm_16k.size > 0:
                    st.chunks_16k.append(pcm_16k)
                    st.total_samples_16k += pcm_16k.size

                if flags & FLAG_EOS:
                    self._emit_voice_buffer_locked(st, is_stream_slice=st.streamed_any, now=ts)
                elif st.total_samples_16k >= STREAM_SPLIT_SAMPLES_16K:
                    self._stream_split_voice_locked(st, now=ts, force=True)
                elif st.total_samples_16k >= NATURAL_PAUSE_SPLIT_MIN_SAMPLES:
                    self._stream_split_voice_locked(st, now=ts, force=False)
                return

            if msg_type == MSG_VOICE_END:
                st = self._voices.pop(voice_id, None)
                if st is not None and st.total_samples_16k >= MIN_CLIP_SAMPLES_16K:
                    self._emit_voice_buffer_locked(st, is_stream_slice=st.streamed_any, now=ts)

    def poll_timeouts(self, now: float | None = None) -> None:
        """Flush pre-buffered short clips fast (160ms) while letting 340ms streaming voices accumulate (650ms)."""
        ts = time.monotonic() if now is None else now
        with self._lock:
            for st in list(self._voices.values()):
                if st.total_samples_16k < MIN_CLIP_SAMPLES_16K:
                    continue
                is_streaming = st.streamed_any or st.total_samples_16k >= STREAM_PREBUFFER_THRESHOLD_SAMPLES
                idle_limit = STREAM_IDLE_FLUSH_SECONDS if is_streaming else SHORT_IDLE_FLUSH_SECONDS
                if (ts - st.last_chunk_at) >= idle_limit:
                    self._emit_voice_buffer_locked(st, is_stream_slice=st.streamed_any, now=ts)

    def flush_all(self, now: float | None = None) -> None:
        ts = time.monotonic() if now is None else now
        with self._lock:
            for st in list(self._voices.values()):
                if st.total_samples_16k >= MIN_CLIP_SAMPLES_16K:
                    self._emit_voice_buffer_locked(st, is_stream_slice=st.streamed_any, now=ts)
            self._voices.clear()

    @staticmethod
    def _find_dry_sentence_pause(frames: list[np.ndarray]) -> int | None:
        """Locate the latest genuine >=160ms dry-stem silence run (a real sentence break).

        Requires at least ~1.8s of speech before the pause and ~0.26s of resumed speech
        after the pause so we never slice trailing silence or chop words mid-clause.
        """
        total = len(frames)
        max_end = total - NATURAL_PAUSE_MIN_TAIL_FRAMES
        if max_end <= NATURAL_PAUSE_MIN_PREFIX_FRAMES + NATURAL_PAUSE_MIN_RUN_FRAMES:
            return None

        rms_vals = [float(np.sqrt(np.mean(np.square(f, dtype=np.float64)))) for f in frames]
        # Require non-trivial speech activity in the tail so we know the next clause actually started.
        if max(rms_vals[max_end:]) < NATURAL_PAUSE_RMS_THRESHOLD * 1.6:
            return None

        best_mid: int | None = None
        run_start: int | None = None
        for idx in range(NATURAL_PAUSE_MIN_PREFIX_FRAMES, max_end):
            if rms_vals[idx] < NATURAL_PAUSE_RMS_THRESHOLD:
                if run_start is None:
                    run_start = idx
            else:
                if run_start is not None and (idx - run_start) >= NATURAL_PAUSE_MIN_RUN_FRAMES:
                    best_mid = (run_start + idx) // 2
                run_start = None
        if run_start is not None and (max_end - run_start) >= NATURAL_PAUSE_MIN_RUN_FRAMES:
            best_mid = (run_start + max_end) // 2
        return best_mid

    def _stream_split_voice_locked(self, st: _VoiceState, now: float, *, force: bool = True) -> None:
        """Split a long dry monologue at a genuine sentence pause (>=2.4s) or quiet trough at hard cap (5.2s)."""
        audio = np.concatenate(st.chunks_16k) if len(st.chunks_16k) > 1 else st.chunks_16k[0]
        n_frames = audio.size // VAD_WINDOW_SAMPLES
        if n_frames < 16:
            return
        frames = [
            audio[i * VAD_WINDOW_SAMPLES : (i + 1) * VAD_WINDOW_SAMPLES]
            for i in range(n_frames)
        ]

        pause_idx = self._find_dry_sentence_pause(frames)
        if pause_idx is not None:
            cut_idx = pause_idx
            overlap = 0  # Cutting cleanly inside a true >=160ms silence pause needs zero overlap.
        elif force:
            cut_idx = find_quiet_cut_index(frames, lookback_windows=STREAM_LOOKBACK_WINDOWS, min_prefix=24)
            overlap = STREAM_OVERLAP_SAMPLES
        else:
            return

        cut_sample = cut_idx * VAD_WINDOW_SAMPLES
        emit_audio = audio[:cut_sample].copy()
        keep_start = max(0, cut_sample - overlap)
        tail = audio[keep_start:].copy()

        st.streamed_any = True
        st.chunks_16k = [tail] if tail.size > 0 else []
        st.total_samples_16k = tail.size

        if emit_audio.size >= MIN_CLIP_SAMPLES_16K:
            self._enqueue_job_locked(st.voice_id, st.channel, emit_audio, is_stream_slice=True, now=now)

    def _emit_voice_buffer_locked(self, st: _VoiceState, is_stream_slice: bool, now: float) -> None:
        if not st.chunks_16k or st.total_samples_16k < MIN_CLIP_SAMPLES_16K:
            st.chunks_16k.clear()
            st.total_samples_16k = 0
            return
        audio = np.concatenate(st.chunks_16k) if len(st.chunks_16k) > 1 else st.chunks_16k[0]
        st.chunks_16k.clear()
        st.total_samples_16k = 0
        self._enqueue_job_locked(st.voice_id, st.channel, audio, is_stream_slice=is_stream_slice, now=now)

    def _enqueue_job_locked(
        self,
        voice_id: int,
        channel: SubtitleChannel,
        audio: np.ndarray,
        is_stream_slice: bool,
        now: float,
    ) -> None:
        self._seq += 1
        priority = 0 if channel == SubtitleChannel.COMMENTARY else 1
        job = _DryStemJob(
            priority=priority,
            seq=self._seq,
            voice_id=voice_id,
            channel=channel,
            samples_16k=audio,
            is_stream_slice=is_stream_slice,
            submitted_at=now,
            enqueued_mono=time.monotonic(),
        )
        with self._queue_cond:
            if self._queue_closed:
                return
            if len(self._pending_jobs) >= self.max_queue_size:
                # Prefer evicting the oldest PA_DJ item first, else oldest commentary item,
                # so live commentary never gets displaced by older backlog.
                evict_idx = 0
                best_key: tuple[int, int] | None = None
                for idx, pending in enumerate(self._pending_jobs):
                    key = (-pending.priority, pending.seq)  # priority=1 (PA) smaller -priority -> evicted first
                    if best_key is None or key < best_key:
                        best_key = key
                        evict_idx = idx
                self._pending_jobs.pop(evict_idx)
                self.dropped_overflow += 1
            self._pending_jobs.append(job)
            self._queue_cond.notify()

    def _ticker_loop(self) -> None:
        while not self._stop_event.wait(0.04):
            self.poll_timeouts()

    def _pop_next_job(self) -> _DryStemJob | None:
        with self._queue_cond:
            while not self._pending_jobs and not self._queue_closed:
                self._queue_cond.wait(timeout=0.2)
            if not self._pending_jobs:
                return None
            # Pick highest priority (0=COMMENTARY before 1=PA_DJ), then oldest seq.
            best_idx = 0
            best_key = (self._pending_jobs[0].priority, self._pending_jobs[0].seq)
            for idx in range(1, len(self._pending_jobs)):
                cand = (self._pending_jobs[idx].priority, self._pending_jobs[idx].seq)
                if cand < best_key:
                    best_key = cand
                    best_idx = idx
            return self._pending_jobs.pop(best_idx)

    def _worker_loop(self) -> None:
        while True:
            job = self._pop_next_job()
            if job is None:
                break
            if self.stale_drop_ms > 0:
                age_ms = (time.monotonic() - job.enqueued_mono) * 1000.0
                if age_ms > self.stale_drop_ms:
                    self.dropped_stale += 1
                    continue
            try:
                self._process_job(job)
            except Exception as exc:
                if self._on_status:
                    err_low = str(exc).lower()
                    if "timed out" in err_low or "timeout" in err_low:
                        self._on_status(
                            "XAudio2 干声翻译超时（可能游戏已占满显存/GPU；可在设置中将 GPU 卸载层数调至 20~24 或改用 3B 模型）"
                        )
                    else:
                        self._on_status(f"XAudio2 干声处理异常：{exc}")

    def _is_valid_channel_text(self, text: str, channel: SubtitleChannel) -> bool:
        if is_valid_speech_text(text):
            return True
        if channel == SubtitleChannel.PA_DJ:
            # Allow short punchy PA calls (e.g., "Three!", "Defense!") that are >= 3 letters
            cleaned = text.strip()
            alnum = sum(1 for c in cleaned if c.isalnum())
            if alnum >= 3 and len(cleaned) <= 24:
                return True
        return False

    def _process_job(self, job: _DryStemJob) -> None:
        t0 = time.monotonic()
        dur_ms = (job.samples_16k.size / float(TARGET_SR)) * 1000.0
        if job.samples_16k.size < MIN_CLIP_SAMPLES_16K:
            return
        # Skip digital silence or ultra-quiet breath tails (prevents Parakeet "Mm-hmm." hallucinations)
        peak = float(np.max(np.abs(job.samples_16k)))
        rms = float(np.sqrt(np.mean(np.square(job.samples_16k, dtype=np.float64))))
        if peak < 0.010 or rms < 0.004:
            return

        exact_hash = ""
        norm_hash = ""
        if self.cache is not None and self.audio_config.enable_dry_stem_cache:
            exact_hash, norm_hash = compute_dry_stem_hashes(job.samples_16k)
            cached = self.cache.lookup(exact_hash, norm_hash, job.channel.value)
            if cached is not None:
                # Re-apply latest phonetic fixes + deterministic rules to cached English so stale
                # rows from older versions (e.g. "MPs"->"秒", "Here's Sheck."->"塞奇上场了", "By 16"->"还剩16秒")
                # heal automatically on first encounter without deleting commentary_cache.sqlite3!
                re_en = self.glossary.correct_asr_text(cached.english)
                det_zh = (
                    self.glossary.lookup_catchphrase(re_en)
                    or self.glossary.lookup_exact_entity(re_en)
                    or lookup_deterministic_translation(re_en, self.glossary)
                )
                if det_zh is not None:
                    if re_en != cached.english or det_zh != cached.chinese:
                        self.cache.store(
                            exact_hash=exact_hash,
                            norm_hash=norm_hash,
                            channel=job.channel.value,
                            duration_ms=int(round(dur_ms)),
                            english=re_en,
                            chinese=det_zh,
                        )
                    elapsed_ms = (time.monotonic() - t0) * 1000.0
                    self._emit_subtitle(
                        channel=job.channel,
                        provider=ProviderKind.FINGERPRINT,
                        original=re_en,
                        translation=det_zh,
                        metrics=LatencyMetrics(
                            buf_ms=round(dur_ms, 1),
                            vad_wait_ms=0.0,
                            asr_ms=0.0,
                            translate_ms=0.0,
                            total_ms=round(elapsed_ms, 1),
                            cache_hit=True,
                        ),
                    )
                    return

                en_changed = re_en != cached.english
                cached_zh = cached.chinese
                mc_en = self.glossary.config.mycareer_name_en.strip()
                mc_zh = self.glossary.config.mycareer_name_zh.strip()
                if mc_en and mc_zh and mc_en.lower() != mc_zh.lower():
                    import re as _re

                    cached_zh = _re.sub(
                        rf"(?<![A-Za-z0-9]){_re.escape(mc_en)}(?![A-Za-z0-9])",
                        mc_zh,
                        cached_zh,
                        flags=_re.IGNORECASE,
                    )

                if not en_changed and not has_english_leak(cached_zh) and not has_prompt_leak(cached_zh):
                    elapsed_ms = (time.monotonic() - t0) * 1000.0
                    self._emit_subtitle(
                        channel=job.channel,
                        provider=ProviderKind.FINGERPRINT,
                        original=cached.english,
                        translation=cached_zh,
                        metrics=LatencyMetrics(
                            buf_ms=round(dur_ms, 1),
                            vad_wait_ms=0.0,
                            asr_ms=0.0,
                            translate_ms=0.0,
                            total_ms=round(elapsed_ms, 1),
                            cache_hit=True,
                        ),
                    )
                    return

        t_asr0 = time.monotonic()
        raw_en = self.recognizer.decode(job.samples_16k, TARGET_SR).strip()
        asr_ms = (time.monotonic() - t_asr0) * 1000.0
        if not self._is_valid_channel_text(raw_en, job.channel):
            return

        fixed_en = self.glossary.correct_asr_text(raw_en)
        zh, translate_ms, tr_cache = self.translator.translate(fixed_en)
        if not zh.strip():
            return

        if (
            self.cache is not None
            and self.audio_config.enable_dry_stem_cache
            and exact_hash
            and not has_english_leak(zh)
            and not has_prompt_leak(zh)
        ):
            self.cache.store(
                exact_hash=exact_hash,
                norm_hash=norm_hash,
                channel=job.channel.value,
                duration_ms=int(round(dur_ms)),
                english=fixed_en,
                chinese=zh,
            )

        total_ms = (time.monotonic() - t0) * 1000.0
        self._emit_subtitle(
            channel=job.channel,
            provider=ProviderKind.XAUDIO2_DRY,
            original=fixed_en,
            translation=zh,
            metrics=LatencyMetrics(
                buf_ms=round(dur_ms, 1),
                vad_wait_ms=0.0,
                asr_ms=round(asr_ms, 1),
                translate_ms=round(translate_ms, 1),
                total_ms=round(total_ms, 1),
                cache_hit=tr_cache,
            ),
        )

    def _emit_subtitle(
        self,
        channel: SubtitleChannel,
        provider: ProviderKind,
        original: str,
        translation: str,
        metrics: LatencyMetrics,
    ) -> None:
        if self._on_subtitle is None:
            return
        self._utterance_id += 1
        dur = estimate_display_seconds(translation)
        if channel == SubtitleChannel.PA_DJ:
            dur = min(3.8, max(2.0, dur * 0.85))
        event = SubtitleEvent(
            utterance_id=self._utterance_id,
            original=original,
            translation=translation,
            provider=provider,
            channel=channel,
            speaker="现场DJ" if channel == SubtitleChannel.PA_DJ else "解说",
            display_seconds=dur,
            metrics=metrics,
        )
        self._on_subtitle(event)

    def _drain_queue_discard(self) -> None:
        with self._queue_cond:
            self._pending_jobs.clear()


def feed_binary_stream(
    read_exact: Callable[[int], bytes | None],
    processor: DryStemSessionProcessor,
    stop_event: threading.Event,
) -> None:
    """Read framed `PipePacketHeader` + payload records from any byte stream."""
    while not stop_event.is_set():
        hdr_bytes = read_exact(HEADER_SIZE)
        if not hdr_bytes or len(hdr_bytes) < HEADER_SIZE:
            break
        magic, msg_type, channel, flags, voice_id, sample_rate, payload_len = HEADER_STRUCT.unpack(hdr_bytes)
        if magic != PIPE_MAGIC or payload_len > MAX_PAYLOAD_BYTES:
            break
        payload = b""
        if payload_len > 0:
            payload = read_exact(payload_len) or b""
            if len(payload) < payload_len:
                break
        processor.handle_packet(
            msg_type=msg_type,
            wire_channel=channel,
            flags=flags,
            voice_id=voice_id,
            sample_rate=sample_rate,
            payload=payload,
        )


def _build_permissive_pipe_security():
    """Build a local Win32 SECURITY_ATTRIBUTES (NULL DACL) with explicit 64-bit ctypes signatures."""
    try:
        import ctypes
        from ctypes import wintypes

        class SECURITY_ATTRIBUTES(ctypes.Structure):
            _fields_ = [
                ("nLength", wintypes.DWORD),
                ("lpSecurityDescriptor", wintypes.LPVOID),
                ("bInheritHandle", wintypes.BOOL),
            ]

        advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
        advapi32.InitializeSecurityDescriptor.argtypes = [wintypes.LPVOID, wintypes.DWORD]
        advapi32.InitializeSecurityDescriptor.restype = wintypes.BOOL
        advapi32.SetSecurityDescriptorDacl.argtypes = [
            wintypes.LPVOID,
            wintypes.BOOL,
            wintypes.LPVOID,
            wintypes.BOOL,
        ]
        advapi32.SetSecurityDescriptorDacl.restype = wintypes.BOOL

        sd_buf = ctypes.create_string_buffer(64)
        if not advapi32.InitializeSecurityDescriptor(ctypes.byref(sd_buf), 1):
            return None, None
        if not advapi32.SetSecurityDescriptorDacl(ctypes.byref(sd_buf), True, None, False):
            return None, None
        sa = SECURITY_ATTRIBUTES()
        sa.nLength = ctypes.sizeof(SECURITY_ATTRIBUTES)
        sa.lpSecurityDescriptor = ctypes.addressof(sd_buf)
        sa.bInheritHandle = False
        return sa, sd_buf
    except Exception:
        return None, None


class XAudio2NamedPipeBridge:
    """Zero-dependency Windows Named Pipe server receiving dry stems from xaudio2_9redist.dll."""

    def __init__(
        self,
        pipe_name: str,
        processor: DryStemSessionProcessor,
        on_connection_change: Callable[[bool], None] | None = None,
        on_status: StatusCallback | None = None,
    ) -> None:
        self.pipe_name = pipe_name
        self.processor = processor
        self._on_connection_change = on_connection_change
        self._on_status = on_status
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._connected = False

    @property
    def is_connected(self) -> bool:
        return self._connected

    def start(self) -> None:
        if self._thread is not None or sys.platform != "win32":
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._serve_loop, name="xaudio2-pipe-server", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if sys.platform == "win32" and self._thread is not None:
            # Wake blocking ConnectNamedPipe cleanly by opening and closing the pipe once.
            try:
                import ctypes

                kernel32 = ctypes.windll.kernel32
                GENERIC_WRITE = 0x40000000
                OPEN_EXISTING = 3
                INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
                h = kernel32.CreateFileW(self.pipe_name, GENERIC_WRITE, 0, None, OPEN_EXISTING, 0, None)
                if h != INVALID_HANDLE_VALUE:
                    kernel32.CloseHandle(h)
            except Exception:
                pass
            self._thread.join(timeout=2.0)
            self._thread = None

    def _set_connected(self, state: bool) -> None:
        if self._connected == state:
            return
        self._connected = state
        if self._on_connection_change is not None:
            try:
                self._on_connection_change(state)
            except Exception:
                pass

    def _serve_loop(self) -> None:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateNamedPipeW.argtypes = [
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.LPVOID,
        ]
        kernel32.CreateNamedPipeW.restype = wintypes.HANDLE
        kernel32.ConnectNamedPipe.argtypes = [wintypes.HANDLE, wintypes.LPVOID]
        kernel32.ConnectNamedPipe.restype = wintypes.BOOL
        kernel32.ReadFile.argtypes = [
            wintypes.HANDLE,
            wintypes.LPVOID,
            wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),
            wintypes.LPVOID,
        ]
        kernel32.ReadFile.restype = wintypes.BOOL
        kernel32.DisconnectNamedPipe.argtypes = [wintypes.HANDLE]
        kernel32.DisconnectNamedPipe.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        PIPE_ACCESS_INBOUND = 0x00000001
        PIPE_TYPE_BYTE = 0x00000000
        PIPE_READMODE_BYTE = 0x00000000
        PIPE_WAIT = 0x00000000
        ERROR_PIPE_CONNECTED = 535
        INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
        sec_attr, _sd_keepalive = _build_permissive_pipe_security()
        use_custom_sd = sec_attr is not None
        last_pipe_err = 0

        while not self._stop_event.is_set():
            sec_ptr = ctypes.byref(sec_attr) if (use_custom_sd and sec_attr is not None) else None
            handle = kernel32.CreateNamedPipeW(
                self.pipe_name,
                PIPE_ACCESS_INBOUND,
                PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT,
                4,
                0,
                262144,
                0,
                sec_ptr,
            )
            if (handle == INVALID_HANDLE_VALUE or not handle) and use_custom_sd:
                # Immediately fall back to default Windows security descriptor if custom SD is rejected.
                use_custom_sd = False
                handle = kernel32.CreateNamedPipeW(
                    self.pipe_name,
                    PIPE_ACCESS_INBOUND,
                    PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT,
                    4,
                    0,
                    262144,
                    0,
                    None,
                )
            if handle == INVALID_HANDLE_VALUE or not handle:
                err = ctypes.get_last_error()
                if err != last_pipe_err:
                    last_pipe_err = err
                    if self._on_status:
                        self._on_status(
                            f"⚠️ XAudio2 命名管道创建失败 (Win32 err={err})，请检查是否已有另一个字幕实例在后台运行"
                        )
                time.sleep(0.5)
                continue
            last_pipe_err = 0

            try:
                ok = kernel32.ConnectNamedPipe(handle, None)
                if not ok and ctypes.get_last_error() != ERROR_PIPE_CONNECTED:
                    continue
                if self._stop_event.is_set():
                    break

                self._set_connected(True)

                def _read_exact(n: int) -> bytes | None:
                    chunks: list[bytes] = []
                    remaining = n
                    while remaining > 0 and not self._stop_event.is_set():
                        buf = ctypes.create_string_buffer(remaining)
                        read_n = wintypes.DWORD(0)
                        res = kernel32.ReadFile(handle, buf, remaining, ctypes.byref(read_n), None)
                        if not res or read_n.value == 0:
                            return None
                        chunks.append(buf.raw[: read_n.value])
                        remaining -= read_n.value
                    return b"".join(chunks) if remaining == 0 else None

                feed_binary_stream(_read_exact, self.processor, self._stop_event)
            finally:
                self._set_connected(False)
                self.processor.reset_session()
                try:
                    kernel32.DisconnectNamedPipe(handle)
                except Exception:
                    pass
                try:
                    kernel32.CloseHandle(handle)
                except Exception:
                    pass
                if not self._stop_event.is_set() and self._on_status:
                    self._on_status("NBA 2K27 干声连接已断开，等待重新连接（或自动回退 WASAPI）...")
