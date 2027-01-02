"""Command-line entrypoint for NBA 2K27 Subtitles (HUD, live, download, replay, devices, doctor)."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import signal
import sys
import threading
import time

from . import __version__
from .assets import AssetManager
from .audio.capture import WavFileAudioSource, list_audio_devices
from .config import AppConfig, project_root
from .pipeline import SubtitlePipeline
from .providers.asr_provider import LiveAsrSubtitleProvider
from .types import ProviderKind, SubtitleChannel, SubtitleEvent
from .ui.web_overlay import WebOverlayServer


def _default_config_path(_cfg: AppConfig, override: str | None) -> Path:
    if override:
        return Path(override).expanduser().resolve()
    return project_root() / "config.json"


def _cmd_download(cfg: AppConfig, args: argparse.Namespace) -> int:
    if args.model_preset:
        cfg.translation.model_preset = args.model_preset
    if args.runtime:
        cfg.translation.runtime_backend = args.runtime
    if args.no_china_mirrors:
        cfg.prefer_china_mirrors = False

    assets = AssetManager(cfg)
    missing = assets.missing_assets()
    if not missing:
        print(f"[OK] 所有离线模型和运行库均已通过完整性校验：{cfg.resolved_data_dir()}")
        return 0

    print(f"模型存放目录：{cfg.resolved_data_dir()}")
    print(f"需要下载/修复 {len(missing)} 项离线资产：")
    for spec in missing:
        reason = assets.verify_asset(spec)
        print(f"  - {spec.display_name}（原因：{reason}）")

    last_print = [0.0]

    def _progress(label: str, received: int, total: int) -> None:
        now = time.monotonic()
        if now - last_print[0] < 0.25 and (total == 0 or received < total):
            return
        last_print[0] = now
        mb_r = received / (1024 * 1024)
        if total > 0:
            pct = min(100.0, received * 100.0 / total)
            mb_t = total / (1024 * 1024)
            sys.stdout.write(f"\r  {mb_r:6.1f} / {mb_t:6.1f} MB ({pct:5.1f}%)")
        else:
            sys.stdout.write(f"\r  已下载 {mb_r:6.1f} MB")
        sys.stdout.flush()

    def _status(msg: str) -> None:
        sys.stdout.write(f"\n[下载] {msg}\n")
        sys.stdout.flush()

    assets.ensure_all(progress_cb=_progress, status_cb=_status)
    print("\n[OK] 全部模型与本地 llama-server 下载校验完成！")
    return 0


def _cmd_devices(_cfg: AppConfig, _args: argparse.Namespace) -> int:
    devs = list_audio_devices()
    if not devs:
        if sys.platform != "win32":
            print("当前非 Windows 系统；WASAPI 扬声器回环仅在 Windows 可用。可使用 `replay <audio.wav>` 测试。")
        else:
            print("未检测到可用的 WASAPI 回环设备（请确认已安装 PyAudioWPatch 且系统有活跃音频输出设备）。")
        return 0
    print("可用的 Windows WASAPI 扬声器回环设备：")
    for d in devs:
        tag = " [默认]" if d.is_default else ""
        print(f"  {d.device_id:<12} | {d.sample_rate:>6} Hz | {d.channels}ch | {d.name}{tag}")
    return 0


def _cmd_doctor(cfg: AppConfig, _args: argparse.Namespace) -> int:
    bridge_dll = project_root() / "tools" / "xaudio2_bridge" / "xaudio2_9redist.dll"
    print(f"NBA 2K27 Subtitles v{__version__}")
    print(f"Python:      {sys.version.split()[0]} ({sys.platform})")
    print(f"Models dir:  {cfg.resolved_data_dir()}")
    print(f"Glossary:    {cfg.resolved_glossary_path()} (exists={cfg.resolved_glossary_path().exists()})")
    print(f"Audio mode:  {cfg.audio.source_mode} (PA/DJ={cfg.audio.enable_pa_channel}, dry_cache={cfg.audio.enable_dry_stem_cache})")
    print(f"XAudio2 DLL: {bridge_dll} (exists={bridge_dll.exists()})")
    from .audio.vad_asr import detect_sherpa_cuda_available

    print(f"Display:     {cfg.hud.display_mode} (PA HUD={cfg.hud.show_pa_hud})")
    print(f"ASR device:  provider={cfg.asr.provider} (sherpa_cuda_wheel={detect_sherpa_cuda_available()})")
    print(f"LLM preset:  {cfg.translation.model_preset} / backend={cfg.translation.runtime_backend} / ngl={cfg.translation.gpu_layers}")
    for mod in ("numpy", "scipy", "httpx", "sherpa_onnx", "PySide6", "pyaudiowpatch", "psutil"):
        try:
            __import__(mod)
            status = "已安装"
        except ImportError:
            status = "未安装"
        print(f"  依赖 {mod:<15}: {status}")
    if sys.platform != "win32":
        print(f"  PATH llama-server  : {shutil.which('llama-server') or '未找到'}")
    assets = AssetManager(cfg)
    missing = assets.missing_assets()
    if not missing:
        print("离线模型状态: 全部就绪（完整性校验通过）")
    else:
        print("离线模型状态: 存在缺失或损坏项目（运行 `Download-Models.bat` 或 `nba2k-subtitles download` 自动修复）：")
        for m in missing:
            print(f"  - {m.display_name}: {assets.verify_asset(m)}")
    return 0


def _print_event(ev: SubtitleEvent) -> None:
    if ev.is_draft:
        return
    m = ev.metrics
    ch = "[现场DJ] " if ev.channel == SubtitleChannel.PA_DJ else ""
    if ev.provider == ProviderKind.FINGERPRINT or m.cache_hit:
        tag = "CACHE秒出"
    elif ev.provider == ProviderKind.XAUDIO2_DRY:
        tag = f"干声 ASR {m.asr_ms:.0f}ms + LLM {m.translate_ms:.0f}ms"
    else:
        tag = f"VAD {m.vad_wait_ms:.0f}ms + ASR {m.asr_ms:.0f}ms + LLM {m.translate_ms:.0f}ms"
    print(f"{ch}[#{ev.utterance_id} | 总计 {m.total_ms:.0f}ms | {tag}]")
    print(f"  中: {ev.translation}")
    print(f"  英: {ev.original}")


def _cmd_replay(cfg: AppConfig, args: argparse.Namespace) -> int:
    wav_path = Path(args.wav_file).expanduser().resolve()
    if not wav_path.exists():
        print(f"找不到音频文件：{wav_path}", file=sys.stderr)
        return 2

    eof_event = threading.Event()
    source = WavFileAudioSource(
        wav_path=wav_path,
        target_sample_rate=cfg.audio.sample_rate,
        chunk_ms=cfg.audio.chunk_ms,
        realtime=not args.fast,
        center_weighted=cfg.audio.center_weighted_mix,
        on_eof=eof_event.set,
    )
    provider = LiveAsrSubtitleProvider(cfg, audio_source=source)
    pipeline = SubtitlePipeline(cfg, primary_provider=provider)
    pipeline.add_status_sink(lambda m: print(f"[状态] {m}"))
    pipeline.add_subtitle_sink(_print_event)

    pipeline.start()
    try:
        while not eof_event.wait(timeout=0.2):
            pass
        provider.flush()
        time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n已中断。")
    finally:
        pipeline.stop(drain=True)

    st = pipeline.stats()
    print(
        f"\n=== 回放统计 ===\n"
        f"总字幕条数: {st.total_events} (缓存/金句直出: {st.cache_hits})\n"
        f"端到端延迟: 中位数 {st.median_total_ms:.0f} ms | P95 {st.p95_total_ms:.0f} ms\n"
        f"耗时拆解  : ASR 中位数 {st.median_asr_ms:.0f} ms | 翻译中位数 {st.median_translate_ms:.0f} ms"
    )
    return 0


def _cmd_live(cfg: AppConfig, _args: argparse.Namespace) -> int:
    pipeline = SubtitlePipeline(cfg)
    pipeline.add_status_sink(lambda m: print(f"[状态] {m}"))
    pipeline.add_subtitle_sink(_print_event)

    web_overlay: WebOverlayServer | None = None
    if cfg.hud.enable_web_overlay:
        web_overlay = WebOverlayServer(cfg.hud)
        web_overlay.start()
        pipeline.add_subtitle_sink(web_overlay.publish)
        print(f"[OBS 字幕源] {web_overlay.url}")

    stop_event = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop_event.set())

    pipeline.start()
    try:
        while not stop_event.wait(timeout=0.5):
            pass
    finally:
        pipeline.stop()
        if web_overlay is not None:
            web_overlay.stop()
    return 0


def _cmd_hud(cfg: AppConfig, cfg_path: Path) -> int:
    try:
        from .ui.hud import run_hud_app

        return run_hud_app(cfg, cfg_path)
    except Exception:
        import traceback

        try:
            err_dir = project_root() / "logs"
            err_dir.mkdir(parents=True, exist_ok=True)
            err_file = err_dir / "startup_error.log"
            err_file.write_text(
                f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] HUD startup failed:\n"
                + traceback.format_exc(),
                encoding="utf-8",
            )
        except Exception:
            pass
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nba2k-subtitles",
        description="NBA 2K27 低延迟纯本地实时解说中文字幕工具",
    )
    parser.add_argument("--config", help="配置文件路径 (JSON)")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("hud", help="启动仿 Veyra 透明置顶悬浮字幕 HUD（默认命令）")
    sub.add_parser("live", help="无界面命令行监听模式（同时提供 OBS 本地网页字幕源）")
    sub.add_parser("devices", help="列出可用的 Windows WASAPI 扬声器回环设备")
    sub.add_parser("doctor", help="检查 Python 依赖、模型资产和配置状态")

    dl = sub.add_parser("download", help="下载离线语音识别模型、llama-server 与本地翻译模型")
    dl.add_argument("--model-preset", choices=["qwen2.5-7b-q4", "qwen2.5-3b-q4", "qwen2.5-1.5b-q4"], help="本地翻译模型规格")
    dl.add_argument("--runtime", choices=["vulkan", "cuda12", "cpu"], help="llama.cpp 后端类型")
    dl.add_argument("--no-china-mirrors", action="store_true", help="优先直连 GitHub / HuggingFace")

    rp = sub.add_parser("replay", help="回放本地 WAV 音频测试 NBA 解说识别与翻译延迟")
    rp.add_argument("wav_file", help="16-bit PCM WAV 音频文件路径")
    rp.add_argument("--fast", action="store_true", help="取消实时限速，尽快跑完回放")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    default_cfg = AppConfig()
    cfg_path = _default_config_path(default_cfg, args.config)
    cfg = AppConfig.load(cfg_path) if cfg_path.exists() else default_cfg

    cmd = args.command or "hud"
    if cmd == "download":
        return _cmd_download(cfg, args)
    if cmd == "devices":
        return _cmd_devices(cfg, args)
    if cmd == "doctor":
        return _cmd_doctor(cfg, args)
    if cmd == "replay":
        return _cmd_replay(cfg, args)
    if cmd == "live":
        return _cmd_live(cfg, args)
    if cmd == "hud":
        return _cmd_hud(cfg, cfg_path)
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
