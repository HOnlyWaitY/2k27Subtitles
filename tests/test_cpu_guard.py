"""Unit tests for CPU core isolation, llama-server --poll 0 / -t flags, and migrated config thread capping."""

from __future__ import annotations

from pathlib import Path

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


def test_llama_server_build_command_disables_spin_poll_and_caps_threads_and_ctx() -> None:
    # Simulate an old copied config.json with context_size=1024
    cfg = TranslationConfig(context_size=1024, context_turns=0, gpu_layers=99)
    srv = ManagedLlamaServer(
        executable=Path("llama-server.exe"),
        model_path=Path("qwen2.5-7b.gguf"),
        config=cfg,
        cpu_isolate_cores=2,
    )
    srv.port = 18080
    cmd = srv.build_command(gpu_choice=("Vulkan0", "NVIDIA GeForce RTX 5070 Ti"))

    assert cmd[cmd.index("-c") + 1] == "512"
    assert cmd[cmd.index("-b") + 1] == "256"
    assert cmd[cmd.index("-ub") + 1] == "256"
    assert cmd[cmd.index("-t") + 1] == "2"
    assert cmd[cmd.index("-tb") + 1] == "2"
    assert cmd[cmd.index("--poll") + 1] == "0"
    assert cmd[cmd.index("--device") + 1] == "Vulkan0"


def test_effective_asr_threads_caps_legacy_six_threads_to_isolated_cores() -> None:
    # Even if user copies an old config.json with num_threads=6, cpu_isolate_cores=2 caps it to 2!
    cfg = AppConfig(asr=AsrConfig(num_threads=6, cpu_isolate_cores=2))
    provider = LiveAsrSubtitleProvider(cfg)
    assert provider._effective_asr_threads() == 2

    cfg_unrestricted = AppConfig(asr=AsrConfig(num_threads=4, cpu_isolate_cores=0))
    provider2 = LiveAsrSubtitleProvider(cfg_unrestricted)
    assert provider2._effective_asr_threads() == 4
