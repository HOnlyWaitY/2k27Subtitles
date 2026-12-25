"""Unit tests for the Phase 2 SQLite DryStemCache and dual-hash audio fingerprinting."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from nba2k_subtitles.cache.dry_stem_cache import (
    DryStemCache,
    compute_dry_stem_hashes,
    trim_dry_silence,
)


def _synth_voice(freq_hz: float = 280.0, seconds: float = 0.8, amp: float = 0.5) -> np.ndarray:
    t = np.arange(int(16000 * seconds), dtype=np.float32) / 16000.0
    env = np.sin(np.pi * t / seconds).astype(np.float32)
    wave = (np.sin(2.0 * np.pi * freq_hz * t) + 0.35 * np.sin(2.0 * np.pi * (freq_hz * 2.1) * t))
    return (wave * env * amp).astype(np.float32)


def test_trim_dry_silence_removes_leading_and_trailing_zeros() -> None:
    lead = np.zeros(2400, dtype=np.float32)
    body = _synth_voice(seconds=0.5, amp=0.4)
    tail = np.zeros(3200, dtype=np.float32)
    padded = np.concatenate([lead, body, tail])

    trimmed = trim_dry_silence(padded)
    assert trimmed.size < padded.size
    assert abs(trimmed.size - body.size) < 900


def test_hashes_are_exact_and_volume_invariant() -> None:
    body = _synth_voice(freq_hz=310.0, seconds=0.9, amp=0.7)
    padded_loud = np.concatenate([np.zeros(1200, dtype=np.float32), body, np.zeros(1600, dtype=np.float32)])
    padded_quiet = np.concatenate([np.zeros(400, dtype=np.float32), body * 0.55, np.zeros(900, dtype=np.float32)])

    exact_a, norm_a = compute_dry_stem_hashes(padded_loud)
    exact_b, norm_b = compute_dry_stem_hashes(padded_quiet)

    assert exact_a and norm_a
    assert exact_a != exact_b  # Amplitude differs, so exact PCM16 hash differs
    assert norm_a == norm_b    # Normalized quantized hash matches across gain scaling


def test_dry_stem_cache_lookup_channel_isolation_and_persistence(tmp_path: Path) -> None:
    db_path = tmp_path / "commentary_cache.sqlite3"
    clip_comm = _synth_voice(freq_hz=260.0, seconds=0.75, amp=0.6)
    clip_comm_scaled = clip_comm * 0.62
    clip_pa = _synth_voice(freq_hz=440.0, seconds=0.60, amp=0.6)

    ex_c, norm_c = compute_dry_stem_hashes(clip_comm)
    ex_c_s, norm_c_s = compute_dry_stem_hashes(clip_comm_scaled)
    ex_p, norm_p = compute_dry_stem_hashes(clip_pa)

    cache = DryStemCache(db_path)
    assert cache.count() == 0
    assert cache.lookup(ex_c, norm_c, "commentary") is None

    cache.store(ex_c, norm_c, "commentary", 750, "McGrady for three!", "麦迪三分出手！")
    cache.store(ex_p, norm_p, "pa", 600, "Three pointer by Tracy McGrady!", "三分命中——特雷西·麦迪！")
    assert cache.count() == 2

    # Exact hit on commentary increments hit_count
    hit1 = cache.lookup(ex_c, norm_c, "commentary")
    assert hit1 is not None
    assert hit1.chinese == "麦迪三分出手！"
    assert hit1.hit_count == 2

    # Volume-scaled clip hits via norm_hash
    hit2 = cache.lookup(ex_c_s, norm_c_s, "commentary")
    assert hit2 is not None
    assert hit2.chinese == "麦迪三分出手！"
    assert hit2.hit_count == 3

    # Channel isolation: commentary hash must NOT return under PA channel
    assert cache.lookup(ex_c, norm_c, "pa") is None
    hit_pa = cache.lookup(ex_p, norm_p, "pa")
    assert hit_pa is not None
    assert hit_pa.chinese == "三分命中——特雷西·麦迪！"
    cache.close()

    # Persists across reopen
    reopened = DryStemCache(db_path)
    assert reopened.count() == 2
    hit3 = reopened.lookup(ex_c, norm_c, "commentary")
    assert hit3 is not None
    assert hit3.hit_count == 4
    reopened.close()
