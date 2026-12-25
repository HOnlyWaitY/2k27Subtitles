"""Audio capture sources: Windows WASAPI loopback, center-weighted downmix, and WAV replay."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from math import gcd
from pathlib import Path
import sys
import threading
import time
from typing import Callable
import wave

import numpy as np

from ..config import AudioConfig
from ..types import AudioChunk, StatusCallback

AudioCallback = Callable[[AudioChunk], None]


@dataclass(frozen=True)
class AudioDeviceInfo:
    """Describes an available capture / WASAPI loopback endpoint."""

    device_id: str
    name: str
    host_api: str
    sample_rate: int
    channels: int
    is_loopback: bool = False
    is_default: bool = False


def downmix_to_mono(samples: np.ndarray, center_weighted: bool = True) -> np.ndarray:
    """Convert mono/stereo/surround float32 PCM to mono float32.

    For 5.1/7.1 surround streams (6 or 8 channels in standard Windows channel
    order: FL, FR, FC, LFE, BL, BR, ...), NBA 2K routes commentary predominantly
    to the Front Center (FC) channel while crowd noise sits in surrounds.
    Weighting FC=0.625 and FL/FR=0.1875 (matching Veyra-NRVideo's approach)
    dramatically boosts commentary SNR before VAD/ASR.
    """
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 1:
        return np.ascontiguousarray(arr, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] == 0:
        raise ValueError(f"Expected 1-D or 2-D PCM array, got shape {arr.shape}")
    channels = arr.shape[1]
    if channels == 1:
        return np.ascontiguousarray(arr[:, 0], dtype=np.float32)
    if channels == 2 or not center_weighted or channels < 6:
        return np.ascontiguousarray(arr.mean(axis=1), dtype=np.float32)
    # 5.1 / 7.1: FL=0, FR=1, FC=2; suppress LFE & rear crowd channels.
    weights = np.zeros(channels, dtype=np.float32)
    weights[0] = 0.1875
    weights[1] = 0.1875
    weights[2] = 0.6250
    return np.ascontiguousarray(arr @ weights, dtype=np.float32)


def resample_pcm(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Resample 1-D float32 PCM from `src_rate` to `dst_rate`."""
    arr = np.asarray(samples, dtype=np.float32)
    if src_rate == dst_rate or arr.size == 0:
        return np.ascontiguousarray(arr, dtype=np.float32)
    try:
        from scipy.signal import resample_poly

        divisor = gcd(int(src_rate), int(dst_rate))
        up = int(dst_rate) // divisor
        down = int(src_rate) // divisor
        out = resample_poly(arr, up, down)
        return np.ascontiguousarray(out, dtype=np.float32)
    except ImportError:
        # Pure-NumPy fallback when scipy is absent.
        duration = arr.size / float(src_rate)
        target_len = max(1, int(round(duration * dst_rate)))
        old_idx = np.linspace(0.0, arr.size - 1, num=arr.size, dtype=np.float64)
        new_idx = np.linspace(0.0, arr.size - 1, num=target_len, dtype=np.float64)
        return np.ascontiguousarray(np.interp(new_idx, old_idx, arr), dtype=np.float32)


def find_process_pid(process_name: str) -> int | None:
    """Return PID of a running target process (e.g. NBA2K27.exe), or None."""
    if not process_name.strip():
        return None
    try:
        import psutil
    except ImportError:
        return None
    target = process_name.strip().lower()
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            name = (proc.info.get("name") or "").lower()
            if name == target:
                return int(proc.info["pid"])
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return None


def list_audio_devices() -> list[AudioDeviceInfo]:
    """Enumerate Windows WASAPI loopback speaker endpoints (or empty on non-Windows)."""
    if sys.platform != "win32":
        return []
    try:
        import pyaudiowpatch as pyaudio
    except ImportError:
        return []

    devices: list[AudioDeviceInfo] = []
    with pyaudio.PyAudio() as pa:
        default_loopback_idx: int | None = None
        try:
            default_lb = pa.get_default_wasapi_loopback()
            default_loopback_idx = int(default_lb["index"])
        except Exception:
            default_loopback_idx = None

        for dev in pa.get_loopback_device_info_generator():
            if int(dev.get("maxInputChannels", 0)) <= 0:
                continue
            idx = int(dev["index"])
            devices.append(
                AudioDeviceInfo(
                    device_id=f"loopback:{idx}",
                    name=str(dev["name"]),
                    host_api="Windows WASAPI Loopback",
                    sample_rate=int(dev["defaultSampleRate"]),
                    channels=int(dev["maxInputChannels"]),
                    is_loopback=True,
                    is_default=(idx == default_loopback_idx),
                )
            )
    return devices


class AudioSource(ABC):
    """Abstract PCM audio producer emitting 16 kHz mono float32 AudioChunks."""

    @abstractmethod
    def start(
        self,
        on_chunk: AudioCallback,
        on_status: StatusCallback | None = None,
    ) -> None:
        """Begin delivering AudioChunk callbacks."""

    @abstractmethod
    def stop(self) -> None:
        """Stop capture and release audio device handles."""


class WasapiLoopbackSource(AudioSource):
    """Windows WASAPI speaker loopback capture via PyAudioWPatch.

    Captures the active speaker render endpoint (including NBA 2K27 game audio)
    with zero game injection and optional 5.1/7.1 center-channel weighting.
    """

    def __init__(self, config: AudioConfig) -> None:
        self.config = config
        self._stop_event = threading.Event()
        self._pa = None
        self._stream = None
        self._lock = threading.Lock()
        self._on_status: StatusCallback | None = None

    def _emit_status(self, msg: str) -> None:
        if self._on_status is not None:
            self._on_status(msg)

    def _resolve_loopback_device(self, pa) -> dict:
        if self.config.device.startswith("loopback:"):
            idx = int(self.config.device.split(":", 1)[1])
            info = pa.get_device_info_by_index(idx)
            if not info.get("isLoopbackDevice"):
                raise ValueError(f"Device {self.config.device} is not a WASAPI loopback endpoint")
            return info
        return pa.get_default_wasapi_loopback()

    def start(
        self,
        on_chunk: AudioCallback,
        on_status: StatusCallback | None = None,
    ) -> None:
        if sys.platform != "win32":
            raise RuntimeError("WASAPI loopback capture requires Windows. Use `replay` mode on Linux/macOS.")
        try:
            import pyaudiowpatch as pyaudio
        except ImportError as exc:
            raise RuntimeError(
                "Missing PyAudioWPatch. Install Windows audio dependency: pip install PyAudioWPatch"
            ) from exc

        self._on_status = on_status
        self._stop_event.clear()
        pa = pyaudio.PyAudio()
        try:
            dev = self._resolve_loopback_device(pa)
            src_rate = int(dev["defaultSampleRate"])
            channels = max(1, int(dev["maxInputChannels"]))
            frames_per_buffer = max(256, int(src_rate * self.config.chunk_ms / 1000))

            pid = find_process_pid(self.config.target_process) if self.config.target_process else None
            if pid is not None:
                self._emit_status(
                    f"检测到游戏进程 {self.config.target_process} (PID={pid})，已启动 WASAPI 回环监听：{dev['name']}"
                )
            else:
                self._emit_status(f"已启动 WASAPI 扬声器回环监听：{dev['name']}（等待游戏音频）")

            def _callback(in_data, frame_count, time_info, status_flags):
                if self._stop_event.is_set():
                    return (None, pyaudio.paComplete)
                if not in_data:
                    return (None, pyaudio.paContinue)
                raw = np.frombuffer(in_data, dtype=np.float32)
                expected = frame_count * channels
                if raw.size < expected:
                    return (None, pyaudio.paContinue)
                pcm = raw[:expected].reshape(frame_count, channels)
                mono = downmix_to_mono(pcm, center_weighted=self.config.center_weighted_mix)
                resampled = resample_pcm(mono, src_rate, self.config.sample_rate)
                on_chunk(
                    AudioChunk(
                        samples=resampled,
                        sample_rate=self.config.sample_rate,
                        timestamp=time.monotonic(),
                    )
                )
                return (None, pyaudio.paContinue)

            stream = pa.open(
                format=pyaudio.paFloat32,
                channels=channels,
                rate=src_rate,
                input=True,
                input_device_index=int(dev["index"]),
                frames_per_buffer=frames_per_buffer,
                stream_callback=_callback,
            )
            with self._lock:
                self._pa = pa
                self._stream = stream
            stream.start_stream()
        except Exception:
            pa.terminate()
            raise

    def stop(self) -> None:
        self._stop_event.set()
        with self._lock:
            stream, self._stream = self._stream, None
            pa, self._pa = self._pa, None
        if stream is not None:
            try:
                stream.stop_stream()
                stream.close()
            except Exception:
                pass
        if pa is not None:
            try:
                pa.terminate()
            except Exception:
                pass


class WavFileAudioSource(AudioSource):
    """Offline or real-time paced WAV file audio source for testing & benchmarking."""

    def __init__(
        self,
        wav_path: Path,
        target_sample_rate: int = 16000,
        chunk_ms: int = 32,
        realtime: bool = True,
        center_weighted: bool = True,
        on_eof: Callable[[], None] | None = None,
    ) -> None:
        self.wav_path = Path(wav_path)
        self.target_sample_rate = target_sample_rate
        self.chunk_ms = chunk_ms
        self.realtime = realtime
        self.center_weighted = center_weighted
        self.on_eof = on_eof
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @staticmethod
    def load_wav_float32(path: Path, center_weighted: bool = True) -> tuple[np.ndarray, int]:
        """Read PCM WAV (8/16/32-bit int) into mono float32 in [-1.0, 1.0]."""
        with wave.open(str(path), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            rate = wf.getframerate()
            frames = wf.readframes(wf.getnframes())

        if sampwidth == 2:
            data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        elif sampwidth == 4:
            data = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
        elif sampwidth == 1:
            data = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes (use 16-bit PCM WAV)")

        if channels > 1:
            data = data.reshape(-1, channels)
        mono = downmix_to_mono(data, center_weighted=center_weighted)
        return mono, rate

    def start(
        self,
        on_chunk: AudioCallback,
        on_status: StatusCallback | None = None,
    ) -> None:
        self._stop_event.clear()
        mono, src_rate = self.load_wav_float32(self.wav_path, center_weighted=self.center_weighted)
        resampled = resample_pcm(mono, src_rate, self.target_sample_rate)
        step = max(1, int(self.target_sample_rate * self.chunk_ms / 1000))
        if on_status is not None:
            dur = resampled.size / float(self.target_sample_rate)
            mode_label = "实时模拟" if self.realtime else "极速压测"
            on_status(f"正在回放音频 ({mode_label}, {dur:.1f}s): {self.wav_path.name}")

        def _worker() -> None:
            t0 = time.monotonic()
            offset = 0
            while offset < resampled.size and not self._stop_event.is_set():
                end = min(resampled.size, offset + step)
                chunk = resampled[offset:end]
                if self.realtime:
                    due = t0 + end / float(self.target_sample_rate)
                    wait = due - time.monotonic()
                    if wait > 0:
                        self._stop_event.wait(wait)
                        if self._stop_event.is_set():
                            break
                on_chunk(
                    AudioChunk(
                        samples=chunk,
                        sample_rate=self.target_sample_rate,
                        timestamp=time.monotonic(),
                    )
                )
                offset = end
            if self.on_eof is not None and not self._stop_event.is_set():
                self.on_eof()

        self._thread = threading.Thread(target=_worker, name="wav-audio-source", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)


def create_audio_source(config: AudioConfig) -> AudioSource:
    """Factory creating the platform live audio capture source."""
    return WasapiLoopbackSource(config)
