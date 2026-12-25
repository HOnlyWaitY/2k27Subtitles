"""Tests for 5.1 center-weighted downmix, resampling, WAV loading, and VAD/ASR filters."""

from pathlib import Path
import wave

import numpy as np

from nba2k_subtitles.audio.capture import WavFileAudioSource, downmix_to_mono, resample_pcm
from nba2k_subtitles.audio.vad_asr import is_valid_speech_text, rms_dbfs


def test_downmix_51_prioritizes_center_commentary_channel():
    # 5.1 layout: FL, FR, FC (commentary), LFE, BL (crowd), BR (crowd)
    pcm = np.zeros((100, 6), dtype=np.float32)
    pcm[:, 2] = 1.0  # center channel commentary
    pcm[:, 4] = 1.0  # rear left crowd
    pcm[:, 5] = 1.0  # rear right crowd

    weighted = downmix_to_mono(pcm, center_weighted=True)
    naive = downmix_to_mono(pcm, center_weighted=False)
    assert np.allclose(weighted, 0.625, atol=1e-4)
    assert np.allclose(naive, 0.5, atol=1e-4)
    assert weighted[0] > naive[0]


def test_resample_48k_to_16k_length():
    x = np.sin(np.linspace(0, 20 * np.pi, 48000, dtype=np.float32))
    y = resample_pcm(x, 48000, 16000)
    assert y.dtype == np.float32
    assert abs(y.size - 16000) <= 4


def test_wav_file_loader_and_rms(tmp_path: Path):
    wav_path = tmp_path / "sample.wav"
    sr = 16000
    t = np.arange(sr // 2, dtype=np.float32) / sr
    tone = (0.5 * np.sin(2 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(tone.tobytes())

    mono, rate = WavFileAudioSource.load_wav_float32(wav_path)
    assert rate == 16000
    assert mono.size == 8000
    assert -12.0 < rms_dbfs(mono) < -6.0
    assert rms_dbfs(np.zeros(512, dtype=np.float32)) == -120.0


def test_speech_anti_hallucination_filter():
    assert is_valid_speech_text("Curry for three!") is True
    assert is_valid_speech_text("   ... !? ") is False
    assert is_valid_speech_text("a") is False
    assert is_valid_speech_text("Yeah.") is False
    assert is_valid_speech_text("Okay.") is False
    # Repeated music-bed hallucination loop rejected.
    assert is_valid_speech_text("thank you thank you thank you ") is False


def test_find_quiet_cut_index_picks_lowest_energy_word_gap():
    from nba2k_subtitles.audio.vad_asr import find_quiet_cut_index

    # 30 loud frames with a quiet 3-frame pause around indices 20-22.
    frames = [np.full(512, 0.5, dtype=np.float32) for _ in range(30)]
    for i in (20, 21, 22):
        frames[i] = np.full(512, 0.01, dtype=np.float32)

    cut = find_quiet_cut_index(frames, lookback_windows=15, min_prefix=8)
    assert 20 <= cut <= 23

