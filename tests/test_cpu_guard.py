"""Unit tests for CPU core isolation, llama-server lean command, CUDA wheel picker, and CUDA->CPU ASR fallback."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types

from nba2k_subtitles.audio.vad_asr import SherpaParakeetRecognizer
from nba2k_subtitles.config import AppConfig, AsrConfig, TranslationConfig
from nba2k_subtitles.cpu_guard import compute_cpu_isolation_plan
from nba2k_subtitles.providers.asr_provider import LiveAsrSubtitleProvider
from nba2k_subtitles.translate.llama_server import ManagedLlamaServer


def test_cpu_isolation_plan_pins_tail_cores_and_reserves_game_cores() -> None:
    p16 = compute_cpu_isolation_plan(isolate_cores=2, total_cpus=16)
    assert p16.enabled is True
    assert p16.isolated_indices == (14, 15)
    assert p16.affinity_mask == ((1 << 14) | (1 << 15))
    assert "14, 15" in p16.describe()

    p24 = compute_cpu_isolation_plan(isolate_cores=2, total_cpus=24)
    assert p24.isolated_indices == (22, 23)

    # Always reserve >= 4 cores for NBA 2K27 + OS on 6-core machines
    p6 = compute_cpu_isolation_plan(isolate_cores=4, total_cpus=6)
    assert p6.enabled is True
    assert p6.isolated_indices == (4, 5)

    # Disabled when <6 logical CPUs or isolate_cores=0
    assert compute_cpu_isolation_plan(isolate_cores=2, total_cpus=4).enabled is False
    assert compute_cpu_isolation_plan(isolate_cores=0, total_cpus=16).enabled is False


def test_llama_server_build_command_restores_fast_gpu_defaults_and_caps_ctx() -> None:
    # Simulate an old copied config.json with context_size=1024
    cfg = TranslationConfig(context_size=1024, context_turns=0, gpu_layers=99)
    srv = ManagedLlamaServer(
        executable=Path("llama-server.exe"),
        model_path=Path("qwen2.5-7b.gguf"),
        config=cfg,
        cpu_isolate_cores=0,
    )
    srv.port = 18080
    cmd = srv.build_command(gpu_choice=("Vulkan0", "NVIDIA GeForce RTX 5070 Ti"))

    assert cmd[cmd.index("-c") + 1] == "512"
    assert cmd[cmd.index("-ngl") + 1] == "99"
    assert cmd[cmd.index("--device") + 1] == "Vulkan0"
    assert "--poll" not in cmd
    assert "-b" not in cmd
    assert "-ub" not in cmd
    assert "-t" not in cmd
    assert "-tb" not in cmd

    cpu_cfg = TranslationConfig(runtime_backend="cpu", context_size=1024, context_turns=0, gpu_layers=99)
    cpu_srv = ManagedLlamaServer(
        executable=Path("llama-server.exe"),
        model_path=Path("qwen2.5-7b.gguf"),
        config=cpu_cfg,
        cpu_isolate_cores=0,
    )
    cpu_srv.port = 18081
    cpu_cmd = cpu_srv.build_command(gpu_choice=None)
    assert cpu_cmd[cpu_cmd.index("-ngl") + 1] == "0"
    assert cpu_cmd[cpu_cmd.index("-t") + 1] == "4"


def test_effective_asr_threads_caps_legacy_six_threads_to_isolated_cores() -> None:
    # Even if user copies an old config.json with num_threads=6, cpu_isolate_cores=2 caps it to 2!
    cfg = AppConfig(asr=AsrConfig(num_threads=6, cpu_isolate_cores=2))
    provider = LiveAsrSubtitleProvider(cfg)
    assert provider._effective_asr_threads() == 2

    cfg_unrestricted = AppConfig(asr=AsrConfig(num_threads=4, cpu_isolate_cores=0))
    provider2 = LiveAsrSubtitleProvider(cfg_unrestricted)
    assert provider2._effective_asr_threads() == 4


def test_pick_sherpa_cuda_wheel_url_selects_highest_matching_cp312_wheel() -> None:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "enable_gpu_asr.py"
    spec = importlib.util.spec_from_file_location("enable_gpu_asr", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    sample_html = """
    <html><body>
      <a href="https://hf-mirror.com/k2-fsa/wheels/sherpa_onnx-1.12.20+cuda12.cudnn9-cp312-cp312-win_amd64.whl">old</a>
      <a href="https://hf-mirror.com/k2-fsa/wheels/sherpa_onnx-1.12.36%2Bcuda12.cudnn9-cp312-cp312-win_amd64.whl">new</a>
      <a href="https://hf-mirror.com/k2-fsa/wheels/sherpa_onnx-2.0.5+cuda13.cudnn9-cp312-cp312-win_amd64.whl">wrong cuda</a>
      <a href="https://hf-mirror.com/k2-fsa/wheels/sherpa_onnx-2.1.0+cuda12.cudnn9-cp311-cp311-win_amd64.whl">wrong py</a>
      <a href="https://hf-mirror.com/k2-fsa/wheels/sherpa_onnx-2.2.0+cuda12.cudnn9-cp312-cp312-manylinux2014_x86_64.whl">wrong os</a>
    </body></html>
    """
    chosen = mod.pick_sherpa_cuda_wheel_url(sample_html, 3, 12, arch="win_amd64")
    assert chosen == "https://hf-mirror.com/k2-fsa/wheels/sherpa_onnx-1.12.36%2Bcuda12.cudnn9-cp312-cp312-win_amd64.whl"

    rel_html = '<a href="wheels/sherpa_onnx-1.12.39+cuda12.cudnn9-cp312-cp312-win_amd64.whl">rel</a>'
    assert (
        mod.pick_sherpa_cuda_wheel_url(
            rel_html, 3, 12, arch="win_amd64", base_url="https://k2-fsa.github.io/sherpa/onnx/cuda-cn.html"
        )
        == "https://k2-fsa.github.io/sherpa/onnx/wheels/sherpa_onnx-1.12.39+cuda12.cudnn9-cp312-cp312-win_amd64.whl"
    )
    assert mod.pick_sherpa_cuda_wheel_url(sample_html, 3, 13, arch="win_amd64") is None


def test_parakeet_int8_locks_to_cpu_without_invoking_cuda(tmp_path: Path, monkeypatch) -> None:
    for fname in ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"):
        (tmp_path / fname).write_bytes(b"stub")

    calls: list[tuple[str, int, str]] = []

    class _FakeOfflineRecognizer:
        @staticmethod
        def from_transducer(**kwargs):
            prov = kwargs.get("provider", "cpu")
            nthr = kwargs.get("num_threads", 0)
            method = kwargs.get("decoding_method", "")
            calls.append((prov, nthr, method))
            return object()

    fake_sherpa = types.ModuleType("sherpa_onnx")
    fake_sherpa.__version__ = "1.12.36+cuda12.cudnn9"
    fake_sherpa.OfflineRecognizer = _FakeOfflineRecognizer
    monkeypatch.setitem(sys.modules, "sherpa_onnx", fake_sherpa)

    # Even if an old config.json requests provider="cuda", int8 Parakeet MUST stay on CPU.
    rec_cuda = SherpaParakeetRecognizer(model_dir=tmp_path, num_threads=4, provider="cuda")
    assert rec_cuda.active_provider == "cpu"
    assert "CPU 动态量化" in rec_cuda.cuda_fallback_error
    assert calls == [("cpu", 4, "greedy_search")]

    # provider="auto" silently picks CPU for int8 without warning noise.
    calls.clear()
    rec_auto = SherpaParakeetRecognizer(model_dir=tmp_path, num_threads=4, provider="auto")
    assert rec_auto.active_provider == "cpu"
    assert rec_auto.cuda_fallback_error == ""
    assert calls == [("cpu", 4, "greedy_search")]
