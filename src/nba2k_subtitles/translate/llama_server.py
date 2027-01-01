"""Managed local llama-server (llama.cpp) subprocess lifecycle with discrete GPU pinning & warmup."""

from __future__ import annotations

import atexit
from collections import deque
from pathlib import Path
import re
import socket
import subprocess
import sys
import threading
import time

import httpx

from ..config import TranslationConfig
from ..types import StatusCallback

_DEVICE_LINE_RE = re.compile(r"^\s*([A-Za-z]+\d+)\s*:\s*(.+?)\s*$")
_IGPU_KEYWORDS = ("intel", "uhd", "iris", "llvmpipe", "microsoft basic", "swiftshader", "radeon(tm) graphics")


def pick_free_port(host: str = "127.0.0.1") -> int:
    """Bind an ephemeral localhost port and return its port number."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def pick_best_gpu_device(list_devices_output: str) -> tuple[str, str] | None:
    """Parse `llama-server --list-devices` and prefer discrete NVIDIA/AMD GPU over iGPU."""
    candidates: list[tuple[int, str, str]] = []
    for line in list_devices_output.splitlines():
        m = _DEVICE_LINE_RE.match(line)
        if not m:
            continue
        dev_id, desc = m.group(1), m.group(2)
        low = desc.lower()
        if any(k in low for k in _IGPU_KEYWORDS):
            score = 10
        elif "nvidia" in low or "rtx" in low or "geforce" in low:
            score = 100
        elif "radeon rx" in low or "amd" in low:
            score = 80
        else:
            score = 40
        candidates.append((score, dev_id, desc))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    _, dev_id, desc = candidates[0]
    return dev_id, desc


class ManagedLlamaServer:
    """Spawns and monitors a dedicated local llama-server instance on discrete GPU/CPU.

    - Explicitly detects and pins the discrete GPU (e.g. RTX 5070 Ti) via `--list-devices`
      so dual-GPU PCs don't accidentally run inference on an integrated GPU.
    - Performs a silent 1-token warmup request before returning ready so Vulkan shader
      compilation never causes first-sentence `timed out` errors.
    - Uses `trust_env=False` on localhost HTTP so Windows system proxies never intercept
      `127.0.0.1` traffic.
    """

    def __init__(
        self,
        executable: Path,
        model_path: Path,
        config: TranslationConfig,
        cpu_isolate_cores: int = 2,
    ) -> None:
        self.executable = Path(executable)
        self.model_path = Path(model_path)
        self.config = config
        self.cpu_isolate_cores = max(0, int(cpu_isolate_cores))
        self.port: int = 0
        self.selected_device: str = ""
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr_tail: deque[str] = deque(maxlen=40)
        self._stderr_thread: threading.Thread | None = None
        self._atexit_registered = False

    @property
    def base_url(self) -> str:
        return f"http://{self.config.host}:{self.port}/v1"

    @property
    def health_url(self) -> str:
        return f"http://{self.config.host}:{self.port}/health"

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _detect_gpu_device(self) -> tuple[str, str] | None:
        if self.config.runtime_backend == "cpu" or int(self.config.gpu_layers) <= 0:
            return None
        kwargs: dict = {
            "capture_output": True,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "timeout": 8.0,
            "cwd": str(self.executable.parent),
        }
        if sys.platform == "win32":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        try:
            res = subprocess.run([str(self.executable), "--list-devices"], **kwargs)
            combined = (res.stdout or "") + "\n" + (res.stderr or "")
            return pick_best_gpu_device(combined)
        except Exception:
            return None

    def build_command(self, gpu_choice: tuple[str, str] | None = None) -> list[str]:
        """Build low-CPU-footprint llama-server command (`-t 2 -tb 2 --poll 0`, lean ctx/batch)."""
        gpu_layers = 0 if self.config.runtime_backend == "cpu" else int(self.config.gpu_layers)
        # Single-sentence translation (context_turns=0) needs <220 tokens; cap at 512 even on old config.json.
        raw_ctx = max(512, int(self.config.context_size))
        ctx_sz = min(raw_ctx, 512) if int(self.config.context_turns) == 0 else raw_ctx
        # Cap ggml CPU threads (2 when GPU-offloaded, or isolated core count) and disable spin-wait (--poll 0).
        cpu_threads = 2 if gpu_layers > 0 else max(2, self.cpu_isolate_cores or 2)
        if self.cpu_isolate_cores > 0:
            cpu_threads = min(cpu_threads, self.cpu_isolate_cores)
        cmd = [
            str(self.executable),
            "-m",
            str(self.model_path),
            "--host",
            self.config.host,
            "--port",
            str(self.port),
            "-c",
            str(ctx_sz),
            "-b",
            "256",
            "-ub",
            "256",
            "-t",
            str(cpu_threads),
            "-tb",
            str(cpu_threads),
            "--poll",
            "0",
            "-ngl",
            str(gpu_layers),
            "-np",
            "1",
            "-fa",
            "auto",
            "--no-webui",
        ]
        if gpu_choice is not None:
            cmd.extend(["--device", gpu_choice[0]])
        return cmd

    def start(self, on_status: StatusCallback | None = None, timeout_s: float = 45.0) -> str:
        """Start llama-server, pin to background CPU cores, wait for `/health`, and warm up GPU shaders."""
        from ..cpu_guard import apply_background_cpu_policy

        if self.running:
            return self.base_url
        if not self.executable.exists():
            raise FileNotFoundError(f"llama-server executable not found: {self.executable}")
        if not self.model_path.exists():
            raise FileNotFoundError(f"GGUF translation model not found: {self.model_path}")

        self.port = self.config.port if self.config.port > 0 else pick_free_port(self.config.host)
        gpu_layers = 0 if self.config.runtime_backend == "cpu" else int(self.config.gpu_layers)
        gpu_choice = self._detect_gpu_device()
        cmd = self.build_command(gpu_choice=gpu_choice)

        if gpu_choice is not None:
            dev_id, desc = gpu_choice
            self.selected_device = f"{dev_id} ({desc})"
            if on_status:
                on_status(f"已锁定独显推理设备: {self.selected_device}")

        if on_status:
            on_status(
                f"正在启动本地翻译引擎 ({self.model_path.name}, ngl={gpu_layers}, poll=0, t={cmd[cmd.index('-t') + 1]})..."
            )

        kwargs: dict = {
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.PIPE,
            "cwd": str(self.executable.parent),
        }
        if sys.platform == "win32":
            create_no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            below_normal = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000)
            kwargs["creationflags"] = create_no_win | below_normal

        self._stderr_tail.clear()
        self._proc = subprocess.Popen(cmd, **kwargs)
        if sys.platform == "win32" and getattr(self._proc, "_handle", None):
            apply_background_cpu_policy(self.cpu_isolate_cores, process_handle=int(self._proc._handle))
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr,
            name="llama-server-stderr",
            daemon=True,
        )
        self._stderr_thread.start()

        if not self._atexit_registered:
            atexit.register(self.stop)
            self._atexit_registered = True

        self._wait_until_ready(timeout_s=timeout_s)
        self._warmup(on_status=on_status)
        if on_status:
            on_status(f"本地翻译引擎已就绪 ({self.base_url})")
        return self.base_url

    def _drain_stderr(self) -> None:
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        try:
            for raw in proc.stderr:
                line = raw.decode("utf-8", errors="replace").rstrip()
                if line:
                    self._stderr_tail.append(line)
        except Exception:
            pass

    def _wait_until_ready(self, timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s
        with httpx.Client(timeout=1.5, trust_env=False) as client:
            while time.monotonic() < deadline:
                if self._proc is None:
                    raise RuntimeError("llama-server process was stopped during startup")
                code = self._proc.poll()
                if code is not None:
                    tail = "\n".join(self._stderr_tail)
                    raise RuntimeError(f"llama-server 启动失败 (exit={code}):\n{tail}")
                try:
                    resp = client.get(self.health_url)
                    if resp.status_code == 200:
                        return
                except httpx.HTTPError:
                    pass
                time.sleep(0.2)
        self.stop()
        tail = "\n".join(self._stderr_tail)
        raise TimeoutError(f"等待本地 llama-server 就绪超时 ({timeout_s:.0f}s):\n{tail}")

    def _warmup(self, on_status: StatusCallback | None = None) -> None:
        """Warm up Vulkan shaders and exact SYSTEM_PROMPT KV-cache prefix before live play."""
        from .translator import SYSTEM_PROMPT

        if on_status:
            on_status("正在预热 GPU 着色器与正式提示词 KV 缓存（避免首句慢/超时）...")
        t0 = time.perf_counter()
        try:
            with httpx.Client(timeout=httpx.Timeout(30.0, connect=3.0), trust_env=False) as client:
                client.post(
                    f"{self.base_url}/chat/completions",
                    json={
                        "model": "local",
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": "Good shot by McGrady."},
                        ],
                        "temperature": 0.1,
                        "max_tokens": 12,
                        "stream": False,
                    },
                )
            ms = (time.perf_counter() - t0) * 1000.0
            if on_status:
                on_status(f"GPU 与 KV 缓存预热完成 ({ms:.0f} ms)")
        except Exception as exc:
            if on_status:
                on_status(f"预热跳过 ({exc})")

    def stop(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=4.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=2.0)
                except Exception:
                    pass
