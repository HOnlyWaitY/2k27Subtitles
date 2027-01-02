"""CPU affinity & priority guard so background ASR/LLM never starves NBA 2K27's main cores.

On Windows (especially Intel hybrid P+E CPUs and multi-core AMD Ryzen CPUs), NBA 2K27
schedules its DX12 render thread, physics, and audio engine primarily on the lower-indexed
performance cores (Core 0..N-3). By pinning both the subtitle process (Parakeet ONNX) and
`llama-server.exe` exclusively to the last `isolate_cores` logical CPUs (E-cores on Intel
hybrid CPUs) at `BELOW_NORMAL_PRIORITY_CLASS`, total plugin CPU usage is physically capped
and game cores remain 100% untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import sys


@dataclass(frozen=True)
class CpuIsolationPlan:
    """Computed logical core mask and human-readable summary."""

    enabled: bool
    total_cpus: int
    isolated_indices: tuple[int, ...]
    affinity_mask: int

    @property
    def effective_cores(self) -> int:
        return len(self.isolated_indices) if self.enabled and self.isolated_indices else self.total_cpus

    def describe(self) -> str:
        if not self.enabled or not self.isolated_indices:
            return f"未启用 CPU 核心隔离（共 {self.total_cpus} 逻辑核）"
        idx_str = ", ".join(str(i) for i in self.isolated_indices)
        pct = int(round(len(self.isolated_indices) * 100.0 / max(1, self.total_cpus)))
        return (
            f"已启用 CPU 核心隔离：仅使用最后 {len(self.isolated_indices)} 个逻辑核 [{idx_str}] / 共 {self.total_cpus} 核"
            f"（物理上限 ≤{pct}% CPU，避开游戏主核）"
        )


def compute_cpu_isolation_plan(
    isolate_cores: int,
    total_cpus: int | None = None,
) -> CpuIsolationPlan:
    """Compute a safe tail-core affinity mask leaving the first cores exclusively for NBA 2K27.

    Requires at least 6 logical CPUs so we always leave >= 4 logical cores for the game.
    """
    ncpu = int(total_cpus if total_cpus is not None else (os.cpu_count() or 1))
    req = max(0, int(isolate_cores))
    if req <= 0 or ncpu < 6:
        return CpuIsolationPlan(enabled=False, total_cpus=ncpu, isolated_indices=(), affinity_mask=0)

    # Never starve the game: always reserve at least 4 lower-indexed cores for NBA 2K27 + OS.
    # Also cap bit-index at 63 for standard single-group Win32 DWORD_PTR affinity masks.
    usable_top = min(ncpu, 64)
    max_bg = max(1, usable_top - 4)
    count = min(req, max_bg)
    start = usable_top - count
    indices = tuple(range(start, usable_top))
    mask = 0
    for idx in indices:
        mask |= 1 << idx
    return CpuIsolationPlan(
        enabled=True,
        total_cpus=ncpu,
        isolated_indices=indices,
        affinity_mask=mask,
    )


def apply_background_cpu_policy(
    isolate_cores: int,
    *,
    process_handle: int | None = None,
) -> CpuIsolationPlan:
    """Apply BELOW_NORMAL priority and tail-core CPU affinity only when isolation is enabled."""
    plan = compute_cpu_isolation_plan(isolate_cores)
    if not plan.enabled or plan.affinity_mask <= 0:
        return plan
    if sys.platform != "win32":
        return plan
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.SetPriorityClass.restype = wintypes.BOOL
        kernel32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
        kernel32.SetProcessAffinityMask.restype = wintypes.BOOL

        handle = process_handle if process_handle is not None else kernel32.GetCurrentProcess()
        BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
        kernel32.SetPriorityClass(handle, BELOW_NORMAL_PRIORITY_CLASS)
        kernel32.SetProcessAffinityMask(handle, ctypes.c_size_t(plan.affinity_mask))
    except Exception:
        pass
    return plan


def configure_passive_omp_env(max_threads: int) -> None:
    """Prevent OpenMP / ONNX Runtime from busy-wait spinning CPU cores between utterances."""
    t = str(max(1, int(max_threads)))
    os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
    os.environ["OMP_NUM_THREADS"] = t
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
