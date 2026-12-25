"""Tests for configuration defaults, serialization, and HybridArbiter."""

from pathlib import Path

from nba2k_subtitles.config import AppConfig
from nba2k_subtitles.types import DisplayMode, HybridArbiter, ProviderKind, SubtitleEvent


def test_default_config_is_chinese_only_and_5070ti_tuned():
    cfg = AppConfig()
    assert cfg.resolved_data_dir().name == "models"
    assert cfg.hud.display_mode == DisplayMode.CHINESE_ONLY.value
    assert cfg.translation.backend == "local_llama"
    assert cfg.translation.runtime_backend == "vulkan"
    assert cfg.translation.model_preset == "qwen2.5-3b-q4"
    assert cfg.audio.target_process == "NBA2K27.exe"
    assert cfg.asr.min_silence_ms <= 300


def test_config_roundtrip_json(tmp_path: Path):
    cfg = AppConfig()
    cfg.hud.font_size = 34
    cfg.glossary.mycareer_name_en = "Chen"
    cfg.glossary.mycareer_name_zh = "陈"
    cfg.translation.model_preset = "qwen2.5-1.5b-q4"

    p = tmp_path / "config.json"
    cfg.save(p)
    loaded = AppConfig.load(p)
    assert loaded.hud.font_size == 34
    assert loaded.glossary.mycareer_name_en == "Chen"
    assert loaded.glossary.mycareer_name_zh == "陈"
    assert loaded.translation.model_preset == "qwen2.5-1.5b-q4"


def test_hybrid_arbiter_prioritizes_fingerprint_over_asr():
    arbiter = HybridArbiter(hold_seconds=2.0)
    asr_ev = SubtitleEvent(1, "hello", "你好", provider=ProviderKind.LIVE_ASR)
    fp_ev = SubtitleEvent(2, "exact", "精翻字幕", provider=ProviderKind.FINGERPRINT)

    assert arbiter.accept(asr_ev, now=10.0) is True
    assert arbiter.accept(fp_ev, now=11.0) is True
    # Suppressed during hold window [11.0, 13.0)
    assert arbiter.accept(asr_ev, now=12.0) is False
    # Re-enabled once fingerprint hold expires
    assert arbiter.accept(asr_ev, now=13.1) is True
