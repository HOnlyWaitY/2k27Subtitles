"""Tests for AssetManager mirror ordering, verification, and safe archive extraction."""

from pathlib import Path
import zipfile

from nba2k_subtitles.assets import AssetManager, LLAMA_RUNTIMES, PARAKEET_ASR_ASSET, SILERO_VAD_ASSET
from nba2k_subtitles.config import AppConfig


def test_asset_mirror_ordering():
    china_first = SILERO_VAD_ASSET.ordered_urls(prefer_china=True)
    global_first = SILERO_VAD_ASSET.ordered_urls(prefer_china=False)
    assert "jsdelivr" in china_first[0] or "gh-proxy" in china_first[0]
    assert global_first[0].startswith("https://github.com/")


def test_asset_manager_detects_missing_and_installed(tmp_path: Path):
    cfg = AppConfig(data_dir=str(tmp_path))
    mgr = AssetManager(cfg)
    missing = mgr.missing_assets(include_windows_runtime=True)
    ids = {m.asset_id for m in missing}
    assert "silero-vad" in ids
    assert "parakeet-tdt-0.6b-v2-int8" in ids
    assert "llama-server-vulkan" in ids
    assert "qwen2.5-3b-q4" in ids

    # Create dummy VAD file and confirm it's detected as installed.
    vad_file = tmp_path / SILERO_VAD_ASSET.relative_target
    vad_file.parent.mkdir(parents=True, exist_ok=True)
    vad_file.write_bytes(b"onnx-stub")
    assert mgr.is_asset_installed(SILERO_VAD_ASSET) is True


def test_zip_extraction_rejects_path_traversal(tmp_path: Path):
    bad_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../../outside.txt", "boom")

    target = tmp_path / "extract"
    try:
        AssetManager._extract_archive(bad_zip, target, "zip")
        assert False, "Expected RuntimeError for path traversal"
    except RuntimeError as exc:
        assert "Unsafe archive entry" in str(exc)
