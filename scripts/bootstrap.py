"""Cross-platform Windows-friendly bootstrapper for NBA 2K27 Subtitles.

Avoids fragile Windows cmd.exe batch parsing issues by handling:
1. Python version / architecture diagnostics
2. Creating `.venv` cleanly
3. Probing PyPI mirrors (official PyPI, Aliyun, Tencent, Tsinghua, USTC) both
   with system proxy and direct (bypassing proxy) to survive broken `pip.ini`
   or VPN/Clash routing conflicts
4. Installing requirements with explicit `--index-url`, `--trusted-host`, and
   `PIP_CONFIG_FILE=os.devnull` so stale global `pip.ini` cannot interfere
5. Launching `nba2k_subtitles` with `PYTHONPATH=src` (zero build-isolation failures)
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
VENV_DIR = ROOT / ".venv"
REQ_FILE = ROOT / "requirements.txt"
SRC_DIR = ROOT / "src"

PYPI_MIRRORS: tuple[tuple[str, str], ...] = (
    ("官方 PyPI (pypi.org)", "https://pypi.org/simple"),
    ("阿里云镜像 (aliyun)", "https://mirrors.aliyun.com/pypi/simple/"),
    ("腾讯云镜像 (tencent)", "https://mirrors.cloud.tencent.com/pypi/simple"),
    ("清华大学镜像 (tuna)", "https://pypi.tuna.tsinghua.edu.cn/simple"),
    ("中科大镜像 (ustc)", "https://pypi.mirrors.ustc.edu.cn/simple"),
)


@dataclass(frozen=True)
class MirrorChoice:
    name: str
    index_url: str
    bypass_proxy: bool


def venv_python(venv_dir: Path = VENV_DIR) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _host_of(url: str) -> str:
    return urllib.parse.urlparse(url).hostname or ""


def probe_mirror(
    index_url: str,
    *,
    bypass_proxy: bool = False,
    timeout: float = 6.0,
) -> tuple[bool, str]:
    """Check whether a PyPI simple index actually serves package listings."""
    probe_url = index_url.rstrip("/") + "/numpy/"
    req = urllib.request.Request(probe_url, headers={"User-Agent": "NBA2K27Subtitles-Bootstrap/0.1.1"})
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if bypass_proxy
        else urllib.request.build_opener()
    )
    try:
        with opener.open(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            body = resp.read(4096).decode("utf-8", errors="ignore").lower()
            if status == 200 and ("numpy" in body or "<a " in body):
                return True, f"HTTP {status}"
            return False, f"HTTP {status} (返回内容异常，可能被代理/防火墙拦截)"
    except urllib.error.HTTPError as exc:
        return False, f"HTTP {exc.code} {exc.reason}"
    except Exception as exc:
        return False, str(exc)


def select_working_mirror(
    mirrors: tuple[tuple[str, str], ...] = PYPI_MIRRORS,
    prober=probe_mirror,
) -> tuple[MirrorChoice | None, list[tuple[str, str, str]]]:
    """Try mirrors with current network settings first, then direct (no proxy)."""
    failures: list[tuple[str, str, str]] = []
    # Pass 1: use default network/system proxy (works for pypi.org behind VPN and normal networks).
    for name, url in mirrors:
        ok, detail = prober(url, bypass_proxy=False)
        if ok:
            return MirrorChoice(name=name, index_url=url, bypass_proxy=False), failures
        failures.append((name, url, detail))
    # Pass 2: bypass system proxy (works when Clash/VPN breaks domestic mirrors).
    for name, url in mirrors:
        ok, detail = prober(url, bypass_proxy=True)
        if ok:
            return MirrorChoice(name=f"{name} [直连]", index_url=url, bypass_proxy=True), failures
        failures.append((f"{name} [直连]", url, detail))
    return None, failures


def ensure_venv(venv_dir: Path = VENV_DIR) -> Path:
    py = venv_python(venv_dir)
    if py.exists():
        return py
    print(f"[1/3] 正在创建独立虚拟环境: {venv_dir}")
    subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)
    if not py.exists():
        raise RuntimeError(f"虚拟环境创建失败，未找到 {py}")
    return py


def check_runtime_deps_installed(py: Path) -> bool:
    """Quick check whether core runtime imports already succeed in `.venv`."""
    check_code = "import numpy, scipy, httpx, sherpa_onnx, PySide6, psutil"
    if os.name == "nt":
        check_code += ", pyaudiowpatch"
    res = subprocess.run([str(py), "-c", check_code], capture_output=True)
    return res.returncode == 0


def build_pip_env(choice: MirrorChoice, base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Build clean env overriding stale global pip.ini and optionally bypassing proxy."""
    env = dict(os.environ if base_env is None else base_env)
    # Ignore any broken global pip.ini (e.g. stale index-url or broken proxy setting).
    env["PIP_CONFIG_FILE"] = os.devnull
    env["PIP_INDEX_URL"] = choice.index_url
    env.pop("PIP_EXTRA_INDEX_URL", None)
    if choice.bypass_proxy:
        for key in list(env.keys()):
            if key.lower() in ("http_proxy", "https_proxy", "all_proxy", "no_proxy"):
                env.pop(key, None)
        env["NO_PROXY"] = "*"
    return env


def install_requirements(py: Path, req_file: Path = REQ_FILE) -> None:
    if check_runtime_deps_installed(py):
        print("[2/3] 运行依赖已安装，跳过 pip 安装。")
        return

    print("[2/3] 正在探测可用的 PyPI 镜像源...")
    choice, failures = select_working_mirror()
    for name, _url, detail in failures:
        print(f"  - 跳过 {name}: {detail}")

    if choice is None:
        print("\n[错误] 全部 PyPI 镜像源均无法连接！")
        proxies = {k: v for k, v in os.environ.items() if "proxy" in k.lower()}
        if proxies:
            print(f"  当前检测到代理环境变量: {proxies}")
        print("  排查建议：")
        print("  1. 如果开了科学上网/Clash/v2ray，请切换规则模式或暂时关闭系统代理后重试；")
        print("  2. 检查是否能用浏览器打开 https://pypi.org/simple/numpy/ ；")
        print("  3. 如果开启了杀毒软件/防火墙拦截 Python 联网，请放行 .venv\\Scripts\\python.exe。")
        raise SystemExit(1)

    host = _host_of(choice.index_url)
    print(f"  ✓ 选用可用镜像源: {choice.name} -> {choice.index_url}")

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
        "-r",
        str(req_file),
    ]
    if choice.bypass_proxy:
        cmd.insert(4, "--proxy=")

    print("  正在安装依赖包（首次约需 1-3 分钟，请耐心等待）...")
    res = subprocess.run(cmd, env=env)
    if res.returncode != 0:
        print("\n[错误] 依赖安装失败！常见原因：")
        print("  1. 若 Python 版本为 3.13 / 3.14，部分音频/推理扩展可能暂无预编译轮子，")
        print("     建议安装 Python 3.12 (64-bit)，删除本目录 .venv 文件夹后重新运行；")
        print("  2. 若提示网络超时，可重新双击重试（已下载的包会自动走本地缓存）。")
        raise SystemExit(res.returncode)


def run_app(py: Path, app_args: list[str]) -> int:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(SRC_DIR) + (os.pathsep + existing_pp if existing_pp else "")
    env["PYTHONUTF8"] = "1"
    if sys.platform == "win32" and app_args and app_args[0] == "hud":
        pyw = py.parent / "pythonw.exe"
        if pyw.exists():
            print("[3/3] 正在无终端启动比赛控制台与悬浮字幕...")
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) | getattr(
                subprocess, "DETACHED_PROCESS", 0x00000008
            )
            subprocess.Popen(
                [str(pyw), "-m", "nba2k_subtitles", *app_args],
                cwd=str(ROOT),
                env=env,
                creationflags=flags,
                close_fds=True,
            )
            return 0
    cmd = [str(py), "-m", "nba2k_subtitles", *app_args]
    print(f"[3/3] 正在启动: nba2k_subtitles {' '.join(app_args)}")
    return subprocess.run(cmd, cwd=str(ROOT), env=env).returncode


def print_banner() -> None:
    bits = struct.calcsize("P") * 8
    ver = platform.python_version()
    print("============================================================")
    print("  NBA 2K27 实时解说中文字幕 — 启动引导程序")
    print(f"  Python {ver} ({bits}-bit) | {sys.executable}")
    print("============================================================")
    if sys.version_info < (3, 10):
        print("[错误] 需要 Python 3.10 ~ 3.12 (64-bit)，当前版本过低！")
        raise SystemExit(1)
    if bits != 64:
        print("[警告] 当前为 32 位 Python，sherpa-onnx / PySide6 需要 64 位 Python！")
    if sys.version_info >= (3, 13):
        print("[提示] 检测到 Python 3.13+；若安装 sherpa-onnx/PyAudioWPatch 失败，建议改用 Python 3.12。")


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    setup_only = "--setup-only" in args
    args = [a for a in args if a != "--setup-only"]
    if not args:
        args = ["hud"]
    print_banner()
    py = ensure_venv()
    install_requirements(py)
    if setup_only:
        print("[OK] 运行环境与依赖已准备就绪。")
        return 0
    return run_app(py, args)


if __name__ == "__main__":
    raise SystemExit(main())
