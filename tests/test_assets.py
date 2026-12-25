"""Tests for AssetManager mirror ordering, integrity verification, and safe archive extraction."""

import hashlib
from pathlib import Path
import zipfile

from nba2k_subtitles.assets import AssetManager, AssetSpec, FileCheck, SILERO_VAD_ASSET, verify_file_check
from nba2k_subtitles.config import AppConfig


def test_asset_mirror_ordering():
    china_first = SILERO_VAD_ASSET.ordered_urls(prefer_china=True)
    global_first = SILERO_VAD_ASSET.ordered_urls(prefer_china=False)
    assert "gh-proxy" in china_first[0]
    assert global_first[0].startswith("https://github.com/")


def test_asset_manager_rejects_corrupt_or_truncated_files(tmp_path: Path):
    cfg = AppConfig(data_dir=str(tmp_path))
    mgr = AssetManager(cfg)
    missing = mgr.missing_assets(include_windows_runtime=True)
    ids = {m.asset_id for m in missing}
    assert "silero-vad" in ids
    assert "parakeet-encoder" in ids
    assert "parakeet-decoder" in ids
    assert "parakeet-joiner" in ids
    assert "parakeet-tokens" in ids
    assert "parakeet-bpe-vocab" in ids
    assert "llama-server-vulkan" in ids
    assert "qwen2.5-3b-q4" in ids

    # Truncated/corrupt stub must be rejected so broken downloads get repaired automatically.
    vad_file = tmp_path / SILERO_VAD_ASSET.relative_target
    vad_file.parent.mkdir(parents=True, exist_ok=True)
    vad_file.write_bytes(b"corrupt-short-stub")
    assert mgr.is_asset_installed(SILERO_VAD_ASSET) is False
    assert "文件大小不符" in (mgr.verify_asset(SILERO_VAD_ASSET) or "")


def test_file_check_verifies_magic_size_and_sha256(tmp_path: Path):
    payload = b"GGUF" + b"\x00" * 100
    f = tmp_path / "model.gguf"
    f.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()

    ok_chk = FileCheck("model.gguf", exact_bytes=len(payload), sha256=digest, magic_prefix=b"GGUF")
    assert verify_file_check(tmp_path, ok_chk) is None

    bad_magic = FileCheck("model.gguf", magic_prefix=b"MZ")
    assert "文件头损坏" in (verify_file_check(tmp_path, bad_magic) or "")

    bad_hash = FileCheck("model.gguf", sha256="0" * 64)
    assert "SHA-256" in (verify_file_check(tmp_path, bad_hash) or "")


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
