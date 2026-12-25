"""Built-in offline model & runtime asset manager with integrity checks and China mirrors.

Downloads and verifies:
1. Silero VAD (`silero_vad.onnx`, exact SHA-256 verified)
2. sherpa-onnx Parakeet TDT 0.6B v2 int8 (English ASR, file size verified)
3. llama.cpp `llama-server` Windows binary (Vulkan default for RTX 5070 Ti; CUDA12/CPU options)
4. Local translation GGUF model (`Qwen2.5-3B-Instruct-Q4_K_M` default for 5070 Ti; `Qwen2.5-1.5B` light option, GGUF magic + size verified)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import shutil
import sys
import tarfile
from typing import Callable
import zipfile

import httpx

from .config import AppConfig

ProgressCallback = Callable[[str, int, int], None]

LLAMA_CPP_TAG = "b13708"


@dataclass(frozen=True)
class FileCheck:
    """Integrity rule for an installed file."""

    rel_path: str
    min_bytes: int = 1
    exact_bytes: int | None = None
    sha256: str = ""
    magic_prefix: bytes = b""


@dataclass(frozen=True)
class AssetSpec:
    """Declarative downloadable asset with ordered direct + China mirror URLs."""

    asset_id: str
    display_name: str
    relative_target: str
    required_files: tuple[str, ...]
    urls_global: tuple[str, ...]
    urls_china: tuple[str, ...]
    archive_format: str = ""  # "", "zip", "tar.bz2"
    strip_prefix: str = ""
    approx_mb: int = 0
    file_checks: tuple[FileCheck, ...] = field(default_factory=tuple)

    def ordered_urls(self, prefer_china: bool = True) -> tuple[str, ...]:
        if prefer_china:
            return self.urls_china + self.urls_global
        return self.urls_global + self.urls_china


# Canonical k2-fsa/sherpa-onnx Silero VAD (exact SHA-256 verified across all mirrors).
SILERO_VAD_ASSET = AssetSpec(
    asset_id="silero-vad",
    display_name="Silero VAD 语音活动检测 (~0.6 MB)",
    relative_target="asr/silero_vad.onnx",
    required_files=("asr/silero_vad.onnx",),
    urls_global=(
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx",
    ),
    urls_china=(
        "https://gh-proxy.com/https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx",
    ),
    approx_mb=1,
    file_checks=(
        FileCheck(
            rel_path="asr/silero_vad.onnx",
            exact_bytes=643854,
            sha256="9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6",
        ),
    ),
)

PARAKEET_ASR_DIR = "asr/parakeet-tdt-0.6b-v2-int8"
_PARAKEET_HF_REV = "84b478d541cdbf0c296a7ab5f1e20a6f8f998114"
_PARAKEET_CN = f"https://hf-mirror.com/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/resolve/{_PARAKEET_HF_REV}"
_PARAKEET_GL = f"https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/resolve/{_PARAKEET_HF_REV}"

# Download Parakeet's 4 raw files directly from hf-mirror / HuggingFace instead of
# a 482MB GitHub tar.bz2 through gh-proxy (faster, resumable per file, no bz2 truncation).
PARAKEET_ASR_ASSETS: tuple[AssetSpec, ...] = (
    AssetSpec(
        asset_id="parakeet-encoder",
        display_name="Parakeet TDT 0.6B 语音编码器 encoder.int8.onnx (~622 MB)",
        relative_target=f"{PARAKEET_ASR_DIR}/encoder.int8.onnx",
        required_files=(f"{PARAKEET_ASR_DIR}/encoder.int8.onnx",),
        urls_global=(f"{_PARAKEET_GL}/encoder.int8.onnx",),
        urls_china=(f"{_PARAKEET_CN}/encoder.int8.onnx",),
        approx_mb=622,
        file_checks=(
            FileCheck(
                f"{PARAKEET_ASR_DIR}/encoder.int8.onnx",
                exact_bytes=652282309,
                sha256="92a10bd9c23936ea0566c29f963bc57c2a5df4261b6a8921c39abea66557ca8b",
            ),
        ),
    ),
    AssetSpec(
        asset_id="parakeet-decoder",
        display_name="Parakeet TDT 0.6B 语音解码器 decoder.int8.onnx (~7 MB)",
        relative_target=f"{PARAKEET_ASR_DIR}/decoder.int8.onnx",
        required_files=(f"{PARAKEET_ASR_DIR}/decoder.int8.onnx",),
        urls_global=(f"{_PARAKEET_GL}/decoder.int8.onnx",),
        urls_china=(f"{_PARAKEET_CN}/decoder.int8.onnx",),
        approx_mb=7,
        file_checks=(
            FileCheck(
                f"{PARAKEET_ASR_DIR}/decoder.int8.onnx",
                exact_bytes=7257753,
                sha256="4d097bae3bac5c96018d5293ba39f1b657296102b142affda40378f38b020f41",
            ),
        ),
    ),
    AssetSpec(
        asset_id="parakeet-joiner",
        display_name="Parakeet TDT 0.6B 连接层 joiner.int8.onnx (~1.7 MB)",
        relative_target=f"{PARAKEET_ASR_DIR}/joiner.int8.onnx",
        required_files=(f"{PARAKEET_ASR_DIR}/joiner.int8.onnx",),
        urls_global=(f"{_PARAKEET_GL}/joiner.int8.onnx",),
        urls_china=(f"{_PARAKEET_CN}/joiner.int8.onnx",),
        approx_mb=2,
        file_checks=(
            FileCheck(
                f"{PARAKEET_ASR_DIR}/joiner.int8.onnx",
                exact_bytes=1739080,
                sha256="77a29f3e5ac7d37074e0af465391b80f314015d5b97f0f90c6c7767f1d56f428",
            ),
        ),
    ),
    AssetSpec(
        asset_id="parakeet-tokens",
        display_name="Parakeet TDT 0.6B 词表 tokens.txt (~9 KB)",
        relative_target=f"{PARAKEET_ASR_DIR}/tokens.txt",
        required_files=(f"{PARAKEET_ASR_DIR}/tokens.txt",),
        urls_global=(f"{_PARAKEET_GL}/tokens.txt",),
        urls_china=(f"{_PARAKEET_CN}/tokens.txt",),
        approx_mb=1,
        file_checks=(
            FileCheck(
                f"{PARAKEET_ASR_DIR}/tokens.txt",
                exact_bytes=9384,
                sha256="ec182b70dd42113aff6c5372c75cac58c952443eb22322f57bbd7f53977d497d",
            ),
        ),
    ),
    AssetSpec(
        asset_id="parakeet-bpe-vocab",
        display_name="Parakeet TDT 0.6B 热词编码表 bpe.vocab (~12 KB)",
        relative_target=f"{PARAKEET_ASR_DIR}/bpe.vocab",
        required_files=(f"{PARAKEET_ASR_DIR}/bpe.vocab",),
        urls_global=(
            "https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/resolve/main/bpe.vocab",
        ),
        urls_china=(
            "https://hf-mirror.com/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/resolve/main/bpe.vocab",
        ),
        approx_mb=1,
        file_checks=(
            FileCheck(
                f"{PARAKEET_ASR_DIR}/bpe.vocab",
                exact_bytes=12441,
                sha256="23286427234a08393da0a6511bbccaf8edab3dc77378279d8b129137a235dbbb",
            ),
        ),
    ),
)

LLAMA_RUNTIMES: dict[str, AssetSpec] = {
    "vulkan": AssetSpec(
        asset_id="llama-server-vulkan",
        display_name=f"llama.cpp {LLAMA_CPP_TAG} Vulkan GPU 推理引擎 (~30 MB)",
        relative_target="runtime/llama-vulkan",
        required_files=(
            "runtime/llama-vulkan/llama-server.exe",
            "runtime/llama-vulkan/llama-server-impl.dll",
            "runtime/llama-vulkan/llama.dll",
            "runtime/llama-vulkan/ggml-vulkan.dll",
        ),
        urls_global=(
            f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_TAG}/llama-{LLAMA_CPP_TAG}-bin-win-vulkan-x64.zip",
        ),
        urls_china=(
            f"https://gh-proxy.com/https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_TAG}/llama-{LLAMA_CPP_TAG}-bin-win-vulkan-x64.zip",
        ),
        archive_format="zip",
        approx_mb=30,
        file_checks=(
            FileCheck("runtime/llama-vulkan/llama-server.exe", min_bytes=4_096, magic_prefix=b"MZ"),
            FileCheck("runtime/llama-vulkan/llama-server-impl.dll", min_bytes=1_000_000, magic_prefix=b"MZ"),
            FileCheck("runtime/llama-vulkan/llama.dll", min_bytes=1_000_000, magic_prefix=b"MZ"),
            FileCheck("runtime/llama-vulkan/ggml-vulkan.dll", min_bytes=1_000_000, magic_prefix=b"MZ"),
        ),
    ),
    "cuda12": AssetSpec(
        asset_id="llama-server-cuda12",
        display_name=f"llama.cpp {LLAMA_CPP_TAG} CUDA 12.4 GPU 推理引擎 (~60 MB)",
        relative_target="runtime/llama-cuda12",
        required_files=(
            "runtime/llama-cuda12/llama-server.exe",
            "runtime/llama-cuda12/llama-server-impl.dll",
            "runtime/llama-cuda12/llama.dll",
        ),
        urls_global=(
            f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_TAG}/llama-{LLAMA_CPP_TAG}-bin-win-cuda-12.4-x64.zip",
        ),
        urls_china=(
            f"https://gh-proxy.com/https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_TAG}/llama-{LLAMA_CPP_TAG}-bin-win-cuda-12.4-x64.zip",
        ),
        archive_format="zip",
        approx_mb=60,
        file_checks=(
            FileCheck("runtime/llama-cuda12/llama-server.exe", min_bytes=4_096, magic_prefix=b"MZ"),
            FileCheck("runtime/llama-cuda12/llama-server-impl.dll", min_bytes=1_000_000, magic_prefix=b"MZ"),
            FileCheck("runtime/llama-cuda12/llama.dll", min_bytes=1_000_000, magic_prefix=b"MZ"),
        ),
    ),
    "cpu": AssetSpec(
        asset_id="llama-server-cpu",
        display_name=f"llama.cpp {LLAMA_CPP_TAG} CPU 推理引擎 (~25 MB)",
        relative_target="runtime/llama-cpu",
        required_files=(
            "runtime/llama-cpu/llama-server.exe",
            "runtime/llama-cpu/llama-server-impl.dll",
            "runtime/llama-cpu/llama.dll",
        ),
        urls_global=(
            f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_TAG}/llama-{LLAMA_CPP_TAG}-bin-win-cpu-x64.zip",
        ),
        urls_china=(
            f"https://gh-proxy.com/https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_TAG}/llama-{LLAMA_CPP_TAG}-bin-win-cpu-x64.zip",
        ),
        archive_format="zip",
        approx_mb=25,
        file_checks=(
            FileCheck("runtime/llama-cpu/llama-server.exe", min_bytes=4_096, magic_prefix=b"MZ"),
            FileCheck("runtime/llama-cpu/llama-server-impl.dll", min_bytes=1_000_000, magic_prefix=b"MZ"),
            FileCheck("runtime/llama-cpu/llama.dll", min_bytes=1_000_000, magic_prefix=b"MZ"),
        ),
    ),
}

LLAMA_CUDA12_RUNTIME_DLLS = AssetSpec(
    asset_id="llama-cudart-12.4",
    display_name=f"llama.cpp {LLAMA_CPP_TAG} CUDA 12.4 运行库 DLL (~190 MB)",
    relative_target="runtime/llama-cuda12",
    required_files=("runtime/llama-cuda12/cublas64_12.dll",),
    urls_global=(
        f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_TAG}/cudart-llama-bin-win-cuda-12.4-x64.zip",
    ),
    urls_china=(
        f"https://gh-proxy.com/https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_TAG}/cudart-llama-bin-win-cuda-12.4-x64.zip",
    ),
    archive_format="zip",
    approx_mb=190,
    file_checks=(FileCheck("runtime/llama-cuda12/cublas64_12.dll", min_bytes=1_000_000, magic_prefix=b"MZ"),),
)

TRANSLATION_MODELS: dict[str, AssetSpec] = {
    "qwen2.5-7b-q4": AssetSpec(
        asset_id="qwen2.5-7b-q4",
        display_name="Qwen2.5-7B-Instruct Q4_K_M 旗舰翻译模型 (~4.36 GB，5070 Ti 最佳准确度)",
        relative_target="llm/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        required_files=("llm/Qwen2.5-7B-Instruct-Q4_K_M.gguf",),
        urls_global=(
            "https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        ),
        urls_china=(
            "https://hf-mirror.com/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        ),
        approx_mb=4466,
        file_checks=(
            FileCheck(
                "llm/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
                exact_bytes=4683074240,
                magic_prefix=b"GGUF",
            ),
        ),
    ),
    "qwen2.5-3b-q4": AssetSpec(
        asset_id="qwen2.5-3b-q4",
        display_name="Qwen2.5-3B-Instruct Q4_K_M 均衡翻译模型 (~1.96 GB，速度极快)",
        relative_target="llm/qwen2.5-3b-instruct-q4_k_m.gguf",
        required_files=("llm/qwen2.5-3b-instruct-q4_k_m.gguf",),
        urls_global=(
            "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf",
        ),
        urls_china=(
            "https://modelscope.cn/models/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/master/qwen2.5-3b-instruct-q4_k_m.gguf",
            "https://hf-mirror.com/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf",
        ),
        approx_mb=2007,
        file_checks=(
            FileCheck(
                "llm/qwen2.5-3b-instruct-q4_k_m.gguf",
                exact_bytes=2104932768,
                magic_prefix=b"GGUF",
            ),
        ),
    ),
    "qwen2.5-1.5b-q4": AssetSpec(
        asset_id="qwen2.5-1.5b-q4",
        display_name="Qwen2.5-1.5B-Instruct Q4_K_M 轻量翻译模型 (~1.05 GB，极速省显存)",
        relative_target="llm/qwen2.5-1.5b-instruct-q4_k_m.gguf",
        required_files=("llm/qwen2.5-1.5b-instruct-q4_k_m.gguf",),
        urls_global=(
            "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_k_m.gguf",
        ),
        urls_china=(
            "https://modelscope.cn/models/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/e8b19c78f775ccbcf6df15ceace6bb5276f09765/qwen2.5-1.5b-instruct-q4_k_m.gguf",
            "https://hf-mirror.com/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_k_m.gguf",
        ),
        approx_mb=1065,
        file_checks=(
            FileCheck(
                "llm/qwen2.5-1.5b-instruct-q4_k_m.gguf",
                exact_bytes=1117320736,
                magic_prefix=b"GGUF",
            ),
        ),
    ),
}


@dataclass(frozen=True)
class ResolvedAssetPaths:
    """Resolved on-disk paths for all runtime components."""

    vad_model: Path
    parakeet_dir: Path
    llama_server_exe: Path | None
    llm_model_gguf: Path | None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def verify_file_check(root: Path, check: FileCheck, *, check_hash: bool = True) -> str | None:
    """Return None if valid, or a human-readable failure reason."""
    p = root / check.rel_path
    if not p.is_file():
        return f"缺失文件 {check.rel_path}"
    size = p.stat().st_size
    if check.exact_bytes is not None and size != check.exact_bytes:
        return f"{check.rel_path} 文件大小不符（实际 {size} 字节，应为 {check.exact_bytes} 字节，可能下载不完整）"
    if size < check.min_bytes:
        return f"{check.rel_path} 文件过小（实际 {size} 字节，应 >= {check.min_bytes} 字节，可能下载损坏）"
    if check.magic_prefix:
        with p.open("rb") as fh:
            head = fh.read(len(check.magic_prefix))
        if head != check.magic_prefix:
            return f"{check.rel_path} 文件头损坏（可能下载到了错误网页或镜像异常）"
    if check_hash and check.sha256:
        actual = _sha256_file(p)
        if actual != check.sha256.lower():
            return f"{check.rel_path} SHA-256 校验不匹配（文件已损坏）"
    return None


class AssetManager:
    """Checks, downloads, and extracts all offline models into `config.data_dir`."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.root = config.resolved_data_dir()

    def required_assets(self, include_windows_runtime: bool | None = None) -> list[AssetSpec]:
        specs: list[AssetSpec] = [SILERO_VAD_ASSET, *PARAKEET_ASR_ASSETS]
        if self.config.translation.backend == "local_llama":
            want_win = (sys.platform == "win32") if include_windows_runtime is None else include_windows_runtime
            if want_win:
                rt_key = self.config.translation.runtime_backend
                if rt_key not in LLAMA_RUNTIMES:
                    raise ValueError(f"Unsupported llama runtime_backend: {rt_key}")
                specs.append(LLAMA_RUNTIMES[rt_key])
                if rt_key == "cuda12":
                    specs.append(LLAMA_CUDA12_RUNTIME_DLLS)
            preset = self.config.translation.model_preset
            if preset not in TRANSLATION_MODELS:
                raise ValueError(f"Unsupported translation model_preset: {preset}")
            specs.append(TRANSLATION_MODELS[preset])
        return specs

    def verify_asset(self, spec: AssetSpec, *, check_hash: bool = False) -> str | None:
        """Return None when asset is intact and ready, else describe what is missing/corrupt."""
        checks = spec.file_checks or tuple(FileCheck(rel_path=rel) for rel in spec.required_files)
        for chk in checks:
            problem = verify_file_check(self.root, chk, check_hash=check_hash)
            if problem is not None:
                return problem
        return None

    def is_asset_installed(self, spec: AssetSpec) -> bool:
        return self.verify_asset(spec, check_hash=False) is None

    def missing_assets(self, include_windows_runtime: bool | None = None) -> list[AssetSpec]:
        return [s for s in self.required_assets(include_windows_runtime) if not self.is_asset_installed(s)]

    def is_ready(self) -> bool:
        return len(self.missing_assets()) == 0

    def resolve_paths(self) -> ResolvedAssetPaths:
        vad_path = self.root / SILERO_VAD_ASSET.relative_target
        parakeet_dir = self.root / PARAKEET_ASR_DIR

        llama_exe: Path | None = None
        llm_gguf: Path | None = None
        if self.config.translation.backend == "local_llama":
            rt_key = self.config.translation.runtime_backend
            if sys.platform == "win32":
                llama_exe = self.root / LLAMA_RUNTIMES[rt_key].relative_target / "llama-server.exe"
            else:
                found = shutil.which("llama-server")
                llama_exe = Path(found) if found else None
            preset = self.config.translation.model_preset
            llm_gguf = self.root / TRANSLATION_MODELS[preset].relative_target

        return ResolvedAssetPaths(
            vad_model=vad_path,
            parakeet_dir=parakeet_dir,
            llama_server_exe=llama_exe,
            llm_model_gguf=llm_gguf,
        )

    def ensure_all(
        self,
        progress_cb: ProgressCallback | None = None,
        status_cb: Callable[[str], None] | None = None,
    ) -> ResolvedAssetPaths:
        self.root.mkdir(parents=True, exist_ok=True)
        for spec in self.missing_assets():
            self.download_asset(spec, progress_cb=progress_cb, status_cb=status_cb)
        return self.resolve_paths()

    def download_asset(
        self,
        spec: AssetSpec,
        progress_cb: ProgressCallback | None = None,
        status_cb: Callable[[str], None] | None = None,
    ) -> None:
        urls = spec.ordered_urls(prefer_china=self.config.prefer_china_mirrors)
        downloads_dir = self.root / "_downloads"
        downloads_dir.mkdir(parents=True, exist_ok=True)
        ext = f".{spec.archive_format}" if spec.archive_format else Path(spec.relative_target).suffix
        part_path = downloads_dir / f"{spec.asset_id}{ext}.part"
        url_meta = downloads_dir / f"{spec.asset_id}{ext}.url"

        last_err: Exception | None = None
        for idx, url in enumerate(urls, start=1):
            # Never resume a .part file produced by a different mirror URL.
            if part_path.exists():
                prev_url = url_meta.read_text(encoding="utf-8").strip() if url_meta.exists() else ""
                if prev_url != url:
                    try:
                        part_path.unlink(missing_ok=True)
                    except PermissionError:
                        # Another thread/process still holds the previous .part file; switch to a fresh temp path.
                        part_path = downloads_dir / f"{spec.asset_id}_m{idx}{ext}.part"
            url_meta.write_text(url, encoding="utf-8")

            if status_cb:
                status_cb(f"正在下载 {spec.display_name}（源 {idx}/{len(urls)}）...")
            try:
                self._download_with_resume(url, part_path, spec.display_name, progress_cb)
                if spec.archive_format:
                    target_dir = self.root / spec.relative_target
                    if status_cb:
                        status_cb(f"正在解压 {spec.display_name}...")
                    self._extract_archive(part_path, target_dir, spec.archive_format, spec.strip_prefix)
                    part_path.unlink(missing_ok=True)
                    url_meta.unlink(missing_ok=True)
                else:
                    dest = self.root / spec.relative_target
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(part_path), str(dest))
                    url_meta.unlink(missing_ok=True)
                problem = self.verify_asset(spec, check_hash=True)
                if problem is not None:
                    # Remove corrupt file so next mirror downloads cleanly.
                    if not spec.archive_format:
                        (self.root / spec.relative_target).unlink(missing_ok=True)
                    raise RuntimeError(f"完整性校验失败: {problem}")
                return
            except Exception as exc:
                last_err = exc
                if "校验失败" in str(exc) or "HTML" in str(exc) or "大小不符" in str(exc):
                    part_path.unlink(missing_ok=True)
                if status_cb:
                    status_cb(f"源 {idx} 下载失败 ({exc})，尝试切换下一个镜像...")
                continue

        raise RuntimeError(f"无法下载 {spec.display_name}，所有镜像均失败。最后错误: {last_err}")

    @staticmethod
    def _download_with_resume(
        url: str,
        dest: Path,
        label: str,
        progress_cb: ProgressCallback | None = None,
    ) -> None:
        existing = dest.stat().st_size if dest.exists() else 0
        headers = {"User-Agent": "NBA2K27Subtitles/0.1.2"}
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"

        with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(30.0, read=60.0)) as client:
            with client.stream("GET", url, headers=headers) as resp:
                if resp.status_code == 416:
                    return
                if resp.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {resp.status_code}")

                ctype = (resp.headers.get("content-type") or "").lower()
                if "text/html" in ctype:
                    raise RuntimeError(f"镜像返回了 HTML 错误页而非二进制模型 ({ctype})")

                mode = "ab" if resp.status_code == 206 and existing > 0 else "wb"
                received = existing if mode == "ab" else 0
                content_len = int(resp.headers.get("content-length") or 0)
                total = (received + content_len) if content_len > 0 else 0

                with dest.open(mode) as fh:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                        if not chunk:
                            continue
                        fh.write(chunk)
                        received += len(chunk)
                        if progress_cb is not None:
                            progress_cb(label, received, total)

                if total > 0 and received < total:
                    raise RuntimeError(f"下载中途断开（已收 {received} / 应为 {total} 字节）")

    @staticmethod
    def _extract_archive(archive_path: Path, target_dir: Path, fmt: str, strip_prefix: str = "") -> None:
        target_dir.mkdir(parents=True, exist_ok=True)
        resolved_target = target_dir.resolve()

        def _safe_dest(member_name: str) -> Path | None:
            rel = member_name.replace("\\", "/")
            if strip_prefix and rel.startswith(strip_prefix):
                rel = rel[len(strip_prefix) :]
            rel = rel.lstrip("/")
            if not rel or rel.endswith("/"):
                return None
            out = (resolved_target / rel).resolve()
            if resolved_target not in out.parents and out != resolved_target:
                raise RuntimeError(f"Unsafe archive entry path: {member_name}")
            return out

        if fmt == "zip":
            with zipfile.ZipFile(archive_path, "r") as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    out = _safe_dest(info.filename)
                    if out is None:
                        continue
                    out.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(info, "r") as src, out.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
        elif fmt == "tar.bz2":
            with tarfile.open(archive_path, "r:bz2") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    out = _safe_dest(member.name)
                    if out is None:
                        continue
                    out.parent.mkdir(parents=True, exist_ok=True)
                    src = tf.extractfile(member)
                    if src is None:
                        continue
                    with src, out.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
        else:
            raise ValueError(f"Unsupported archive format: {fmt}")
