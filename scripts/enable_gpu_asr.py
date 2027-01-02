"""One-click RTX GPU ASR (CUDA 12 + cuDNN 9) installer for NBA 2K27 Subtitles.

Installs:
1. Official PyPI NVIDIA CUDA 12 / cuDNN 9 Windows runtime DLL wheels into `.venv`
   (no manual CUDA Toolkit or cuDNN installer needed).
2. Matching Windows x64 `sherpa-onnx` `+cuda12.cudnn9` wheel from k2-fsa's CUDA
   index (preferring `cuda-cn.html` backed by `hf-mirror.com`, falling back to
   `cuda.html`).
3. Verifies GPU provider initialization against the local Parakeet TDT 0.6B model
   before updating `config.json` to `asr.provider = "cuda"`.
"""

from __future__ import annotations

import html
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from bootstrap import (  # noqa: E402
    _host_of,
    build_pip_env,
    ensure_venv,
    print_banner,
    select_working_mirror,
)

NVIDIA_CUDA12_PACKAGES: tuple[str, ...] = (
    "nvidia-cuda-runtime-cu12",
    "nvidia-cublas-cu12",
    "nvidia-cudnn-cu12",
    "nvidia-cufft-cu12",
    "nvidia-curand-cu12",
    "nvidia-cuda-nvrtc-cu12",
)

SHERPA_CUDA_INDEX_PAGES: tuple[tuple[str, str], ...] = (
    ("k2-fsa CUDA 国内镜像索引 (cuda-cn.html)", "https://k2-fsa.github.io/sherpa/onnx/cuda-cn.html"),
    ("k2-fsa CUDA 官方索引 (cuda.html)", "https://k2-fsa.github.io/sherpa/onnx/cuda.html"),
)

_HREF_RE = re.compile(r"""href\s*=\s*["']([^"']+)["']""", re.IGNORECASE)


def _version_tuple(ver_str: str) -> tuple[int, ...]:
    return tuple(int(part) for part in ver_str.split("."))


def pick_sherpa_cuda_wheel_url(
    html_text: str,
    py_major: int,
    py_minor: int,
    arch: str = "win_amd64",
    base_url: str = "",
) -> str | None:
    """Return the highest-version matching `+cuda12.cudnn9` wheel URL from HTML."""
    cp_tag = f"cp{py_major}{py_minor}"
    pattern = re.compile(
        rf"sherpa_onnx-([0-9]+(?:\.[0-9]+)*)(?:\+|%2[Bb])cuda12\.cudnn9-{cp_tag}-{cp_tag}-{re.escape(arch)}\.whl$",
        re.IGNORECASE,
    )
    matches: list[tuple[tuple[int, ...], str]] = []
    for raw_href in _HREF_RE.findall(html_text):
        href = html.unescape(raw_href.strip())
        # Strip fragment/query when matching filename
        clean_path = urllib.parse.urlsplit(href).path
        filename = clean_path.rsplit("/", 1)[-1]
        m = pattern.match(filename)
        if not m:
            continue
        resolved = urllib.parse.urljoin(base_url, href) if base_url else href
        matches.append((_version_tuple(m.group(1)), resolved))
    if not matches:
        return None
    matches.sort(key=lambda item: item[0], reverse=True)
    return matches[0][1]


def _get_venv_python_version(py: Path) -> tuple[int, int]:
    res = subprocess.run(
        [str(py), "-c", "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')"],
        capture_output=True,
        text=True,
        check=True,
    )
    major_s, minor_s = res.stdout.strip().split(".")
    return int(major_s), int(minor_s)


def _fetch_sherpa_wheel(py_major: int, py_minor: int) -> tuple[str | None, bool, str]:
    """Try index pages with system proxy first, then direct (no proxy)."""
    last_err = ""
    for bypass in (False, True):
        opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({}))
            if bypass
            else urllib.request.build_opener()
        )
        for label, url in SHERPA_CUDA_INDEX_PAGES:
            try:
                req = urllib.request.Request(
                    url, headers={"User-Agent": "NBA2K27Subtitles-GPU-ASR/0.3.5"}
                )
                with opener.open(req, timeout=15.0) as resp:
                    text = resp.read().decode("utf-8", errors="replace")
                wheel_url = pick_sherpa_cuda_wheel_url(
                    text, py_major, py_minor, arch="win_amd64", base_url=url
                )
                if wheel_url:
                    mode_tag = " [直连]" if bypass else ""
                    print(f"  ✓ 从 {label}{mode_tag} 匹配到 wheel:\n    {wheel_url}")
                    return wheel_url, bypass, ""
                last_err = f"{label} 中未找到 cp{py_major}{py_minor} win_amd64 cuda12.cudnn9 wheel"
            except Exception as exc:
                last_err = f"{label}: {exc}"
    return None, False, last_err


def _install_nvidia_runtime_wheels(py: Path) -> None:
    print("[1/4] 正在探测可用 PyPI 镜像源并安装 NVIDIA CUDA 12 / cuDNN 9 运行库...")
    choice, failures = select_working_mirror()
    for name, _url, detail in failures:
        print(f"  - 跳过 {name}: {detail}")
    if choice is None:
        raise RuntimeError("所有 PyPI 镜像源均无法连接，请检查网络或代理设置后重试。")

    host = _host_of(choice.index_url)
    print(f"  ✓ 选用镜像源: {choice.name}")
    env = build_pip_env(choice)
    cmd = [
        str(py),
        "-m",
        "pip",
        "install",
        "--index-url",
        choice.index_url,
        "--trusted-host",
        host,
        *NVIDIA_CUDA12_PACKAGES,
    ]
    if choice.bypass_proxy:
        cmd.insert(4, "--proxy=")
    res = subprocess.run(cmd, env=env)
    if res.returncode != 0:
        raise RuntimeError(f"NVIDIA CUDA 12 / cuDNN 9 运行库安装失败 (exit={res.returncode})")


def _install_sherpa_cuda_wheel(py: Path, wheel_url: str, bypass_proxy: bool) -> None:
    print("[2/4] 正在安装 sherpa-onnx CUDA 12 + cuDNN 9 加速版...")
    env = os.environ.copy()
    env["PIP_CONFIG_FILE"] = os.devnull
    cmd = [str(py), "-m", "pip", "install", "--force-reinstall", "--no-deps"]
    if bypass_proxy:
        cmd.append("--proxy=")
        for key in list(env.keys()):
            if key.lower() in ("http_proxy", "https_proxy", "all_proxy", "no_proxy"):
                env.pop(key, None)
        env["NO_PROXY"] = "*"
    cmd.append(wheel_url)
    res = subprocess.run(cmd, env=env)
    if res.returncode != 0:
        raise RuntimeError(f"sherpa-onnx CUDA wheel 安装失败 (exit={res.returncode})")


def _verify_cuda_asr(py: Path) -> None:
    print("[3/4] 正在验证 RTX 显卡 CUDA 推理与 Parakeet 0.6B 模型加载...")
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(SRC_DIR) + (os.pathsep + existing_pp if existing_pp else "")
    env["PYTHONUTF8"] = "1"
    check_code = r"""
from pathlib import Path
import sys
from nba2k_subtitles.audio.vad_asr import register_nvidia_cuda_dlls, SherpaParakeetRecognizer
from nba2k_subtitles.config import AppConfig

dirs = register_nvidia_cuda_dlls()
print("  已挂载 CUDA DLL 目录数:", len(dirs))
import sherpa_onnx
ver = str(getattr(sherpa_onnx, "__version__", ""))
print("  sherpa_onnx.__version__ =", ver)
if "+cuda" not in ver.lower():
    raise SystemExit(f"ERROR: 当前安装的 sherpa_onnx 不是 CUDA 版本 ({ver})")

cfg_path = Path("config.json")
cfg = AppConfig.load(cfg_path) if cfg_path.exists() else AppConfig()
model_dir = cfg.resolved_data_dir() / "asr" / "parakeet-tdt-0.6b-v2-int8"
if (model_dir / "encoder.int8.onnx").exists():
    rec = SherpaParakeetRecognizer(model_dir=model_dir, num_threads=1, provider="cuda")
    print("  Parakeet active_provider =", rec.active_provider)
    if rec.active_provider != "cuda":
        raise SystemExit(f"ERROR: Parakeet 未能启用 CUDA，已回落至 CPU: {rec.cuda_fallback_error}")
    print("  ✓ Parakeet TDT 0.6B GPU CUDA 加载测试通过！")
else:
    print("  ℹ️ 未检测到本地 Parakeet 模型文件，已完成 CUDA wheel 校验；下载模型后会自动走 GPU。")
"""
    res = subprocess.run([str(py), "-c", check_code], cwd=str(ROOT), env=env)
    if res.returncode != 0:
        raise RuntimeError("CUDA 语音识别自检失败，请查看上方报错信息。")


def _update_config_to_cuda(py: Path) -> None:
    print("[4/4] 正在更新 config.json 启用 CUDA 显卡语音识别（并关闭 CPU 核隔离）...")
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(SRC_DIR) + (os.pathsep + existing_pp if existing_pp else "")
    env["PYTHONUTF8"] = "1"
    update_code = r"""
from pathlib import Path
from nba2k_subtitles.config import AppConfig

cfg_path = Path("config.json")
cfg = AppConfig.load(cfg_path) if cfg_path.exists() else AppConfig()
cfg.asr.provider = "cuda"
cfg.asr.cpu_isolate_cores = 0
cfg.save(cfg_path)
print(f"  ✓ 已保存 {cfg_path.resolve()} -> asr.provider='cuda', asr.cpu_isolate_cores=0")
"""
    subprocess.run([str(py), "-c", update_code], cwd=str(ROOT), env=env, check=True)


def main() -> int:
    print_banner()
    if os.name != "nt":
        print("[提示] 此脚本仅用于 Windows x64 + NVIDIA RTX 显卡安装 CUDA 12 / cuDNN 9 加速包。")
        return 1
    if platform.machine().lower() not in ("amd64", "x86_64"):
        print(f"[错误] 仅支持 Windows x64，当前架构: {platform.machine()}")
        return 1

    py = ensure_venv()
    py_major, py_minor = _get_venv_python_version(py)
    print(f"检测到 .venv Python 版本: {py_major}.{py_minor} (cp{py_major}{py_minor}-win_amd64)")

    try:
        wheel_url, bypass_proxy, err = _fetch_sherpa_wheel(py_major, py_minor)
        if not wheel_url:
            raise RuntimeError(
                f"未找到匹配的 sherpa-onnx CUDA 12 + cuDNN 9 wheel（cp{py_major}{py_minor}）！\n  详情: {err}\n"
                "  建议安装 Python 3.12 (64-bit)，删除 .venv 文件夹后重试。"
            )
        _install_nvidia_runtime_wheels(py)
        _install_sherpa_cuda_wheel(py, wheel_url, bypass_proxy)
        _verify_cuda_asr(py)
        _update_config_to_cuda(py)
    except Exception as exc:
        print(f"\n[错误] 启用 GPU 语音识别失败: {exc}")
        return 1

    print("\n============================================================")
    print("  [完成] RTX 显卡 GPU 语音识别 (CUDA 12 + cuDNN 9) 已就绪！")
    print("  请重新启动 NBA2K27-Subtitles.exe，控制台会显示已运行在 CUDA。")
    print("============================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
