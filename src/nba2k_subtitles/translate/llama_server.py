"""Managed local llama-server (llama.cpp) subprocess lifecycle."""

from __future__ import annotations

import atexit
from collections import deque
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time

import httpx

from ..config import TranslationConfig
from ..types import StatusCallback


def pick_free_port(host: str = "127.0.0.1") -> int:
    """Bind an ephemeral localhost port and return its port number."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


class ManagedLlamaServer:
    """Spawns and monitors a dedicated local llama-server instance on GPU/CPU.

    On RTX 5070 Ti (16 GB VRAM), offloading all layers of Qwen2.5-3B-Instruct Q4_K_M
    uses only ~2.1 GB VRAM and translates a 20-char NBA call in ~60-120 ms.
    """

    def __init__(
        self,
        executable: Path,
        model_path: Path,
        config: TranslationConfig,
    ) -> None:
        self.executable = Path(executable)
        self.model_path = Path(model_path)
        self.config = config
        self.port: int = 0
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

    def start(self, on_status: StatusCallback | None = None, timeout_s: float = 45.0) -> str:
        """Start llama-server and wait until `/health` reports ready."""
        if self.running:
            return self.base_url
        if not self.executable.exists():
            raise FileNotFoundError(f"llama-server executable not found: {self.executable}")
        if not self.model_path.exists():
            raise FileNotFoundError(f"GGUF translation model not found: {self.model_path}")

        self.port = self.config.port if self.config.port > 0 else pick_free_port(self.config.host)
        gpu_layers = 0 if self.config.runtime_backend == "cpu" else int(self.config.gpu_layers)

        cmd = [
            str(self.executable),
            "-m",
            str(self.model_path),
            "--host",
            self.config.host,
            "--port",
            str(self.port),
            "-c",
            str(max(512, int(self.config.context_size))),
            "-ngl",
            str(gpu_layers),
            "-np",
            "1",
        ]
        if on_status:
            on_status(f"正在启动本地翻译引擎 ({self.model_path.name}, ngl={gpu_layers})...")

        kwargs: dict = {
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.PIPE,
            "cwd": str(self.executable.parent),
        }
        if sys.platform == "win32":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

        self._stderr_tail.clear()
        self._proc = subprocess.Popen(cmd, **kwargs)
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
        with httpx.Client(timeout=1.5) as client:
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
