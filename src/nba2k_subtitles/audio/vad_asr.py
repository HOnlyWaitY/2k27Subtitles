"""Low-latency Silero VAD + sherpa-onnx Parakeet TDT 0.6B v2 ASR engine.

Architecture follows Veyra-NRVideo's `AsrWorker.cpp` smart utterance cutting:
- 512-sample (32 ms) Silero VAD framing at 16 kHz with 192 ms pre-roll (never clips sentence starts)
- Natural sentence pause split (`min_silence_ms = 240 ms`)
- Soft clause split after `soft_split_ms = 2400 ms` on any brief ~128 ms breath pause
- Smart energy-trough lookback split at `max_utterance_ms = 4200 ms`: scans the last
  `cut_lookback_ms` (1100 ms) for the quietest natural word gap and carries remaining
  audio cleanly into the next utterance (never chops words in half!)
- Anti-hallucination and filler-word filter ("Yeah.", "Okay.", arena music loops)
"""

from __future__ import annotations

from collections import deque
import ctypes
import os
from pathlib import Path
import queue
import re
import sys
import sysconfig
import threading
import time
from typing import Callable, Protocol

import numpy as np

from ..config import AsrConfig
from ..types import AudioChunk, RecognizedUtterance, StatusCallback

VAD_WINDOW_SAMPLES = 512  # 32 ms at 16 kHz

# Standalone filler / hallucination / dangling function words that spam the HUD or trigger LLM hallucinations.
_FILLER_ONLY = frozenset(
    {
        "yeah",
        "yes",
        "yep",
        "yup",
        "ok",
        "okay",
        "alright",
        "all right",
        "right",
        "uh",
        "um",
        "oh",
        "ah",
        "hmm",
        "mm",
        "mhm",
        "mm hmm",
        "uh huh",
        "huh",
        "wow",
        "the",
        "this",
        "that",
        "and",
        "or",
        "but",
        "of",
        "to",
        "in",
        "for",
        "with",
        "on",
        "at",
        "is",
        "it",
        "it's",
        "a",
        "an",
    }
)
_STRIP_PUNCT_RE = re.compile(r"[^a-z0-9'\s]+")


class VadDetectorProtocol(Protocol):
    """Minimal protocol for Silero VAD (enables lightweight testing)."""

    def is_speech(self, frame_512: np.ndarray) -> bool:
        ...

    def reset(self) -> None:
        ...


class OfflineAsrProtocol(Protocol):
    """Minimal protocol for offline transducer recognizer (enables lightweight testing)."""

    def decode(self, samples: np.ndarray, sample_rate: int) -> str:
        ...


def rms_dbfs(samples: np.ndarray) -> float:
    """Compute RMS level in dBFS (returns -120.0 for silence)."""
    if samples.size == 0:
        return -120.0
    mean_sq = float(np.mean(np.square(samples, dtype=np.float64)))
    if mean_sq <= 1e-12:
        return -120.0
    return 10.0 * float(np.log10(mean_sq))


def find_quiet_cut_index(frames: list[np.ndarray], lookback_windows: int, min_prefix: int = 8) -> int:
    """Find the lowest-energy 3-frame trough inside the tail `lookback_windows` of `frames`.

    Cutting at a natural word/breath energy trough instead of the raw buffer end
    prevents chopping words like "vary" -> "v" during continuous NBA commentary.
    """
    total = len(frames)
    if total <= min_prefix + 4:
        return total
    start = max(min_prefix, total - max(4, lookback_windows))
    end = total - 2
    if start >= end:
        return total

    energies = [float(np.mean(np.square(f, dtype=np.float64))) for f in frames]
    best_idx = end
    best_score = float("inf")
    for idx in range(start, end):
        # 3-frame smoothed energy (~96 ms) picks genuine inter-word pauses over single zero-crossings.
        e = energies[idx - 1] + energies[idx] + energies[idx + 1]
        if e < best_score:
            best_score = e
            best_idx = idx + 1
    return best_idx


def is_valid_speech_text(text: str) -> bool:
    """Filter empty noise, standalone fillers, and repeated hallucination loops."""
    cleaned = text.strip()
    if not cleaned:
        return False
    if not any(ch.isalnum() for ch in cleaned):
        return False
    alnum_count = sum(1 for ch in cleaned if ch.isalnum())
    if alnum_count < 2:
        return False
    norm = " ".join(_STRIP_PUNCT_RE.sub(" ", cleaned.lower()).split())
    if norm in _FILLER_ONLY:
        return False
    # Reject exact 3x+ repeated chunks (common on arena music beds), both char- and word-level.
    compact = " ".join(cleaned.lower().split())
    words = compact.split(" ")
    w_len = len(words)
    for k in range(1, w_len // 3 + 1):
        if w_len % k == 0 and words[:k] * (w_len // k) == words:
            return False
    n = len(compact)
    for unit_len in range(2, min(40, n // 3) + 1):
        if n % unit_len == 0:
            unit = compact[:unit_len]
            if unit * (n // unit_len) == compact:
                return False
    return True


class SherpaSileroVad:
    """Wrapper over sherpa-onnx Silero VAD returning crisp per-window speech detection."""

    def __init__(self, model_path: Path, threshold: float = 0.42, sample_rate: int = 16000) -> None:
        import sherpa_onnx

        cfg = sherpa_onnx.VadModelConfig()
        cfg.silero_vad.model = str(model_path)
        cfg.silero_vad.threshold = float(threshold)
        # Keep internal Silero hangover tiny (60 ms) so our own VadAsrEngine controls pauses cleanly.
        cfg.silero_vad.min_silence_duration = 0.06
        cfg.silero_vad.min_speech_duration = 0.06
        cfg.silero_vad.window_size = VAD_WINDOW_SAMPLES
        cfg.sample_rate = sample_rate
        cfg.num_threads = 1
        cfg.provider = "cpu"
        self._vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=15.0)

    def is_speech(self, frame_512: np.ndarray) -> bool:
        self._vad.accept_waveform(frame_512.tolist())
        while not self._vad.empty():
            self._vad.pop()
        return bool(self._vad.is_speech_detected())

    def reset(self) -> None:
        self._vad.reset()


_CUDA_DLL_DIR_HANDLES: list = []
_CUDA_DLLS_REGISTERED = False
_CUDA_PRELOAD_DLLS = (
    "cudart64_12.dll",
    "cublasLt64_12.dll",
    "cublas64_12.dll",
    "cufft64_11.dll",
    "curand64_10.dll",
    "nvrtc64_120_0.dll",
    "cudnn64_9.dll",
    "cudnn_ops64_9.dll",
    "cudnn_cnn64_9.dll",
)


def register_nvidia_cuda_dlls() -> list[Path]:
    """Discover pip-installed `nvidia/*/bin|lib` CUDA 12 + cuDNN 9 DLL folders on Windows."""
    global _CUDA_DLLS_REGISTERED
    if sys.platform != "win32":
        return []
    if _CUDA_DLLS_REGISTERED:
        return []

    search_roots: list[Path] = []
    seen_roots: set[str] = set()
    candidates = list(sys.path)
    try:
        paths = sysconfig.get_paths()
        for key in ("purelib", "platlib"):
            if paths.get(key):
                candidates.append(paths[key])
    except Exception:
        pass

    for raw in candidates:
        if not raw:
            continue
        p = Path(raw)
        if not p.is_dir():
            continue
        key = str(p.resolve()).lower()
        if key in seen_roots:
            continue
        seen_roots.add(key)
        nv_dir = p / "nvidia"
        if nv_dir.is_dir():
            search_roots.append(nv_dir)

    dll_dirs: list[Path] = []
    seen_dirs: set[str] = set()
    for nv_dir in search_roots:
        for sub in ("bin", "lib"):
            for found in sorted(nv_dir.glob(f"*/{sub}")):
                if found.is_dir():
                    dkey = str(found.resolve()).lower()
                    if dkey not in seen_dirs:
                        seen_dirs.add(dkey)
                        dll_dirs.append(found)

    if dll_dirs:
        add_dll_dir = getattr(os, "add_dll_directory", None)
        path_parts = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
        lower_parts = {p.lower() for p in path_parts}
        for d in dll_dirs:
            ds = str(d)
            if add_dll_dir is not None:
                try:
                    _CUDA_DLL_DIR_HANDLES.append(add_dll_dir(ds))
                except OSError:
                    pass
            if ds.lower() not in lower_parts:
                path_parts.insert(0, ds)
                lower_parts.add(ds.lower())
        os.environ["PATH"] = os.pathsep.join(path_parts)

        for dll_name in _CUDA_PRELOAD_DLLS:
            for d in dll_dirs:
                dll_path = d / dll_name
                if dll_path.is_file():
                    try:
                        ctypes.CDLL(str(dll_path))
                    except OSError:
                        pass
                    break

    _CUDA_DLLS_REGISTERED = True
    return dll_dirs


def detect_sherpa_cuda_available() -> bool:
    """Return True if the installed `sherpa_onnx` wheel is compiled with CUDA support."""
    try:
        register_nvidia_cuda_dlls()
        import sherpa_onnx

        return "+cuda" in str(getattr(sherpa_onnx, "__version__", "")).lower()
    except Exception:
        return False


class SherpaParakeetRecognizer:
    """Wrapper over sherpa-onnx Parakeet TDT 0.6B v2 (int8) with CUDA support & optional BPE hotwords."""

    def __init__(
        self,
        model_dir: Path,
        num_threads: int = 4,
        hotwords_file: Path | None = None,
        hotwords_score: float = 1.6,
        max_active_paths: int = 2,
        provider: str = "cpu",
    ) -> None:
        from ..cpu_guard import configure_passive_omp_env

        req_provider = (provider or "cpu").strip().lower()
        if req_provider not in ("auto", "cuda", "cpu"):
            req_provider = "cpu"

        threads = max(1, min(8, int(num_threads)))
        configure_passive_omp_env(threads)

        encoder = model_dir / "encoder.int8.onnx"
        decoder = model_dir / "decoder.int8.onnx"
        joiner = model_dir / "joiner.int8.onnx"
        tokens = model_dir / "tokens.txt"
        bpe_vocab = model_dir / "bpe.vocab"
        for f in (encoder, decoder, joiner, tokens):
            if not f.exists():
                raise FileNotFoundError(f"Missing Parakeet ASR model file: {f}")

        is_int8_model = encoder.name.lower().endswith(".int8.onnx")
        self.hotwords_active = False
        self.active_provider = "cpu"
        self.cuda_fallback_error = ""
        self._decode_lock = threading.Lock()
        beam_paths = max(2, min(8, int(max_active_paths)))
        has_hotwords = hotwords_file is not None and hotwords_file.is_file() and bpe_vocab.is_file()

        # Never register CUDA DLLs or create a CUDA context for int8 dynamic-quantized models:
        # running int8 Parakeet on CUDA bounces ops across PCIe (~2.3s vs ~0.25s on CPU) and eats VRAM.
        allow_cuda_check = (not is_int8_model) and req_provider in ("auto", "cuda")
        if allow_cuda_check:
            register_nvidia_cuda_dlls()
        import sherpa_onnx

        def _build_transducer(provider_name: str, use_threads: int) -> tuple[object, bool]:
            if has_hotwords:
                try:
                    rec = sherpa_onnx.OfflineRecognizer.from_transducer(
                        encoder=str(encoder),
                        decoder=str(decoder),
                        joiner=str(joiner),
                        tokens=str(tokens),
                        num_threads=use_threads,
                        sample_rate=16000,
                        feature_dim=80,
                        decoding_method="modified_beam_search",
                        max_active_paths=beam_paths,
                        modeling_unit="bpe",
                        bpe_vocab=str(bpe_vocab),
                        hotwords_file=str(hotwords_file),
                        hotwords_score=float(hotwords_score),
                        model_type="nemo_transducer",
                        provider=provider_name,
                    )
                    return rec, True
                except Exception:
                    # Try greedy_search on the SAME provider; if that also fails on cuda,
                    # let the outer CUDA handler capture the error and fall back to CPU.
                    pass
            rec = sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=str(encoder),
                decoder=str(decoder),
                joiner=str(joiner),
                tokens=str(tokens),
                num_threads=use_threads,
                sample_rate=16000,
                feature_dim=80,
                decoding_method="greedy_search",
                model_type="nemo_transducer",
                provider=provider_name,
            )
            return rec, False

        if is_int8_model and req_provider == "cuda":
            self.cuda_fallback_error = (
                "Parakeet int8 为 CPU 动态量化模型，走 CUDA 会跨 PCIe 反复拷回反而慢 10 倍，已自动锁定 CPU 模式"
            )
            try_cuda = False
        elif is_int8_model:
            try_cuda = False
        else:
            sherpa_ver = str(getattr(sherpa_onnx, "__version__", "")).lower()
            try_cuda = (req_provider == "cuda") or (req_provider == "auto" and "+cuda" in sherpa_ver)

        if try_cuda:
            try:
                self._recognizer, self.hotwords_active = _build_transducer("cuda", 1)
                self.active_provider = "cuda"
                return
            except Exception as exc:
                self.cuda_fallback_error = str(exc)
                self.hotwords_active = False

        self._recognizer, self.hotwords_active = _build_transducer("cpu", threads)
        self.active_provider = "cpu"

    def decode(self, samples: np.ndarray, sample_rate: int = 16000) -> str:
        with self._decode_lock:
            stream = self._recognizer.create_stream()
            stream.accept_waveform(sample_rate, samples.astype(np.float32, copy=False))
            self._recognizer.decode_stream(stream)
            return str(stream.result.text).strip()


class VadAsrEngine:
    """Streaming audio framer + adaptive-noise VAD cutter + background ASR worker."""

    def __init__(
        self,
        config: AsrConfig,
        vad: VadDetectorProtocol,
        recognizer: OfflineAsrProtocol,
        sample_rate: int = 16000,
        max_pending: int = 3,
    ) -> None:
        self.config = config
        self.vad = vad
        self.recognizer = recognizer
        self.sample_rate = sample_rate
        self.max_pending = max(1, max_pending)

        self._window_ms = VAD_WINDOW_SAMPLES * 1000.0 / float(sample_rate)
        self._min_silence_windows = max(2, int(round(config.min_silence_ms / self._window_ms)))
        self._soft_silence_windows = max(2, min(self._min_silence_windows, 4))  # ~128 ms clause breath
        self._min_speech_windows = max(2, int(round(config.min_speech_ms / self._window_ms)))
        self._soft_speech_windows = max(
            self._min_speech_windows + 4,
            int(round(config.soft_split_ms / self._window_ms)),
        )
        self._max_speech_windows = max(
            self._soft_speech_windows + 4,
            int(round(config.max_utterance_ms / self._window_ms)),
        )
        self._lookback_windows = max(6, int(round(config.cut_lookback_ms / self._window_ms)))
        self._overlap_windows = max(0, int(round(config.split_overlap_ms / self._window_ms)))
        self._draft_windows = max(4, int(round(config.draft_interval_ms / self._window_ms)))
        self._adaptive_margin_db = float(getattr(config, "adaptive_noise_margin_db", 5.5))

        # Keep 6 pre-roll windows (192 ms) so quiet first syllables are never clipped.
        self._pre_roll: deque[np.ndarray] = deque(maxlen=6)
        # Rolling 3-second RMS history (96 windows, like Veyra's noiseTrackingWindows) for arena floor estimation.
        self._noise_history_db: deque[float] = deque(maxlen=96)
        self._residual = np.empty(0, dtype=np.float32)
        self._speech_frames: list[np.ndarray] = []
        self._in_speech = False
        self._speech_start_ts = 0.0
        self._silence_count = 0
        self._windows_since_draft = 0
        self._utterance_seq = 0
        self._dropped_segments = 0

        self._queue: queue.Queue[tuple[int, np.ndarray, float, float, float, float, bool] | None] = queue.Queue()
        self._on_utterance: Callable[[RecognizedUtterance], None] | None = None
        self._on_status: StatusCallback | None = None
        self._worker: threading.Thread | None = None
        self._running = False
        self._lock = threading.Lock()

    @property
    def dropped_segments(self) -> int:
        return self._dropped_segments

    def start(
        self,
        on_utterance: Callable[[RecognizedUtterance], None],
        on_status: StatusCallback | None = None,
    ) -> None:
        self._on_utterance = on_utterance
        self._on_status = on_status
        self._running = True
        self._worker = threading.Thread(target=self._decode_loop, name="asr-decoder", daemon=True)
        self._worker.start()

    def stop(self) -> None:
        self.flush()
        self._running = False
        self._queue.put(None)
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=4.0)

    def feed_chunk(self, chunk: AudioChunk) -> None:
        """Accept an arbitrary-length 16 kHz mono float32 chunk and slice into 512-sample windows."""
        if not self._running:
            return
        samples = np.asarray(chunk.samples, dtype=np.float32)
        if samples.size == 0:
            return
        with self._lock:
            buf = np.concatenate((self._residual, samples)) if self._residual.size else samples
            offset = 0
            total = buf.size
            while offset + VAD_WINDOW_SAMPLES <= total:
                frame = buf[offset : offset + VAD_WINDOW_SAMPLES]
                offset += VAD_WINDOW_SAMPLES
                self._process_window(frame, chunk.timestamp)
            self._residual = buf[offset:].copy() if offset < total else np.empty(0, dtype=np.float32)

    def flush(self) -> None:
        """Commit any buffered trailing speech (useful at end of WAV replay)."""
        with self._lock:
            if self._in_speech and len(self._speech_frames) >= self._min_speech_windows:
                now = time.monotonic()
                self._commit_segment(end_ts=now, vad_wait_ms=0.0, smart_trough_cut=False)
            self._reset_speech_buffer()

    def _reset_speech_buffer(self) -> None:
        self._speech_frames.clear()
        self._in_speech = False
        self._silence_count = 0
        self._windows_since_draft = 0

    def _is_near_arena_noise_floor(self, db: float) -> bool:
        """Detect relative quiet dips against live arena crowd/music floor."""
        if len(self._noise_history_db) < 24:
            return False
        ordered = sorted(self._noise_history_db)
        floor_db = ordered[len(ordered) // 5]  # 20th percentile = live background bed
        return db <= floor_db + self._adaptive_margin_db

    def _process_window(self, frame: np.ndarray, ts: float) -> None:
        db = rms_dbfs(frame)
        if db > -110.0:
            self._noise_history_db.append(db)
        loud_enough = db >= self.config.noise_gate_db
        speech = self.vad.is_speech(frame) if loud_enough else False

        # Once past soft_split_ms (~1.9s), treat relative dips down to the arena floor as pauses
        # so Silero doesn't stall until max_utterance_ms during continuous crowd roar.
        if (
            speech
            and self._in_speech
            and len(self._speech_frames) >= self._soft_speech_windows
            and self._is_near_arena_noise_floor(db)
        ):
            speech = False

        if speech:
            if not self._in_speech:
                self._in_speech = True
                self._speech_start_ts = ts
                self._speech_frames = list(self._pre_roll)
                self._silence_count = 0
                self._windows_since_draft = 0
            self._speech_frames.append(frame)
            self._silence_count = 0
            self._windows_since_draft += 1

            if (
                self.config.enable_draft_preview
                and self._windows_since_draft >= self._draft_windows
                and len(self._speech_frames) >= self._min_speech_windows
            ):
                self._windows_since_draft = 0
                pcm = np.concatenate(self._speech_frames)
                buf_ms = len(pcm) * 1000.0 / float(self.sample_rate)
                self._enqueue(pcm, self._speech_start_ts, ts, vad_wait_ms=0.0, buf_ms=buf_ms, is_draft=True)

            if len(self._speech_frames) >= self._max_speech_windows:
                self._commit_segment(end_ts=ts, vad_wait_ms=0.0, smart_trough_cut=True)
        else:
            self._pre_roll.append(frame)
            if self._in_speech:
                self._speech_frames.append(frame)
                self._silence_count += 1
                required_silence = (
                    self._soft_silence_windows
                    if len(self._speech_frames) >= self._soft_speech_windows
                    else self._min_silence_windows
                )
                if self._silence_count >= required_silence:
                    trim = max(0, self._silence_count - 2)
                    if trim > 0 and len(self._speech_frames) > trim:
                        self._speech_frames = self._speech_frames[:-trim]
                    if len(self._speech_frames) >= self._min_speech_windows:
                        vad_wait_ms = self._silence_count * self._window_ms
                        self._commit_segment(end_ts=ts, vad_wait_ms=vad_wait_ms, smart_trough_cut=False)
                    else:
                        self._reset_speech_buffer()

    def _commit_segment(self, end_ts: float, vad_wait_ms: float, smart_trough_cut: bool) -> None:
        start_ts = self._speech_start_ts
        if smart_trough_cut:
            cut_idx = find_quiet_cut_index(
                self._speech_frames,
                lookback_windows=self._lookback_windows,
                min_prefix=self._min_speech_windows,
            )
            emit_frames = self._speech_frames[:cut_idx]
            carry_start = max(0, cut_idx - min(2, self._overlap_windows))
            tail_frames = self._speech_frames[carry_start:]
            pcm = np.concatenate(emit_frames)
            self._speech_frames = list(tail_frames)
            self._in_speech = bool(self._speech_frames)
            self._speech_start_ts = end_ts
            self._silence_count = 0
            self._windows_since_draft = 0
        else:
            pcm = np.concatenate(self._speech_frames)
            self._reset_speech_buffer()
        buf_ms = len(pcm) * 1000.0 / float(self.sample_rate)
        self._enqueue(pcm, start_ts, end_ts, vad_wait_ms=vad_wait_ms, buf_ms=buf_ms, is_draft=False)

    def _enqueue(
        self,
        pcm: np.ndarray,
        start_ts: float,
        end_ts: float,
        vad_wait_ms: float,
        buf_ms: float,
        is_draft: bool,
    ) -> None:
        while self._queue.qsize() >= self.max_pending:
            try:
                dropped = self._queue.get_nowait()
                if dropped is None:
                    self._queue.put(None)
                    return
                self._dropped_segments += 1
            except queue.Empty:
                break
        if not is_draft:
            self._utterance_seq += 1
        uid = self._utterance_seq
        self._queue.put((uid, pcm, start_ts, end_ts, vad_wait_ms, buf_ms, is_draft))

    def _decode_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                break
            uid, pcm, start_ts, end_ts, vad_wait_ms, buf_ms, is_draft = item
            t0 = time.perf_counter()
            try:
                text = self.recognizer.decode(pcm, self.sample_rate)
            except Exception as exc:
                if self._on_status is not None:
                    self._on_status(f"ASR 解码异常: {exc}")
                continue
            asr_ms = (time.perf_counter() - t0) * 1000.0
            if not is_valid_speech_text(text):
                continue
            if self._on_utterance is not None:
                self._on_utterance(
                    RecognizedUtterance(
                        utterance_id=uid,
                        text=text,
                        speech_start_at=start_ts,
                        speech_end_at=end_ts,
                        asr_ms=asr_ms,
                        vad_wait_ms=vad_wait_ms,
                        buf_ms=buf_ms,
                        is_draft=is_draft,
                    )
                )
