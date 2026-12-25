"""End-to-end test: synthetic WAV -> VadAsrEngine -> Glossary -> TranslationWorker -> SubtitlePipeline."""

from pathlib import Path
import threading
import wave

import numpy as np

from nba2k_subtitles.audio.capture import WavFileAudioSource
from nba2k_subtitles.config import AppConfig
from nba2k_subtitles.pipeline import SubtitlePipeline
from nba2k_subtitles.providers.asr_provider import LiveAsrSubtitleProvider
from nba2k_subtitles.types import SubtitleEvent


class _EnergyVad:
    """Simple amplitude-based VAD for deterministic E2E testing without ONNX weights."""

    def is_speech(self, frame_512: np.ndarray) -> bool:
        return float(np.max(np.abs(frame_512))) > 0.1

    def reset(self) -> None:
        return None


class _FakeParakeet:
    def __init__(self, lines: list[str]) -> None:
        self._lines = list(lines)
        self._idx = 0

    def decode(self, samples: np.ndarray, sample_rate: int = 16000) -> str:
        if self._idx >= len(self._lines):
            return ""
        text = self._lines[self._idx]
        self._idx += 1
        return text


class _FakeTranslator:
    def translate(self, english_text: str):
        if "Bang" in english_text:
            return "有了！一箭穿心！", 0.5, True
        return f"中文解说：{english_text}", 45.0, False

    def close(self) -> None:
        return None


def _write_two_utterance_wav(path: Path) -> None:
    sr = 16000
    t_speech = np.arange(int(sr * 0.6), dtype=np.float32) / sr
    speech = 0.5 * np.sin(2 * np.pi * 300.0 * t_speech)
    silence = np.zeros(int(sr * 0.5), dtype=np.float32)
    full = np.concatenate([silence[:4000], speech, silence, speech, silence])
    pcm16 = (full * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def test_full_pipeline_e2e_from_wav_to_subtitles(tmp_path: Path):
    wav_path = tmp_path / "nba2k_test.wav"
    _write_two_utterance_wav(wav_path)

    cfg = AppConfig(data_dir=str(tmp_path))
    cfg.asr.min_silence_ms = 220
    cfg.asr.min_speech_ms = 200
    cfg.translation.stale_drop_ms = 5000

    eof = threading.Event()
    source = WavFileAudioSource(wav_path, target_sample_rate=16000, realtime=False, on_eof=eof.set)
    provider = LiveAsrSubtitleProvider(
        cfg,
        audio_source=source,
        vad=_EnergyVad(),
        recognizer=_FakeParakeet(
            [
                "Yanis Antetokounpo drives with the eurostep!",
                "Bang!",
            ]
        ),
        translator=_FakeTranslator(),
    )

    events: list[SubtitleEvent] = []
    got_two = threading.Event()

    def _on_sub(ev: SubtitleEvent) -> None:
        events.append(ev)
        if len(events) >= 2:
            got_two.set()

    pipeline = SubtitlePipeline(cfg, primary_provider=provider)
    pipeline.add_subtitle_sink(_on_sub)
    pipeline.start()
    try:
        assert eof.wait(timeout=5.0)
        provider.flush()
        assert got_two.wait(timeout=5.0)
    finally:
        pipeline.stop(drain=True)

    assert len(events) == 2
    # Verify ASR phonetic correction happened before translation.
    assert "Giannis Antetokounmpo" in events[0].original
    assert "euro-step" in events[0].original
    assert events[0].translation.startswith("中文解说：")
    assert events[1].translation == "有了！一箭穿心！"

    stats = pipeline.stats()
    assert stats.total_events == 2
    assert stats.cache_hits == 1
    assert stats.median_total_ms < 1000.0
