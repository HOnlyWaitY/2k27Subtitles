"""Unified Phase 1 + Phase 2 SubtitleProvider.

Shares a single Parakeet TDT recognizer and a single local llama-server across:
- Phase 2 (preferred when `tools/xaudio2_bridge/xaudio2_9redist.dll` is installed):
  Direct zero-noise XAudio2.9 mono dry stems (`S8` commentary + `S5` arena PA/DJ)
  over Windows Named Pipe + local SQLite `DryStemCache` (0ms repeat lookups).
- Phase 1 (automatic seamless fallback when XAudio2 pipe is not connected):
  WASAPI loopback / WAV -> Silero VAD -> Parakeet ASR -> Local LLM.
"""

from __future__ import annotations

import gc
import sys
import threading
import time
from typing import Callable

from ..assets import AssetManager
from ..audio.capture import AudioSource, create_audio_source
from ..audio.vad_asr import (
    OfflineAsrProtocol,
    SherpaParakeetRecognizer,
    SherpaSileroVad,
    VadAsrEngine,
    VadDetectorProtocol,
)
from ..cache.dry_stem_cache import DryStemCache
from ..config import AppConfig
from ..glossary import NbaGlossary
from ..translate.llama_server import ManagedLlamaServer
from ..translate.translator import (
    NbaTranslator,
    TextTranslatorProtocol,
    TranslationWorker,
)
from ..types import (
    AudioChunk,
    ProviderKind,
    StatusCallback,
    SubtitleCallback,
    SubtitleProvider,
)
from .xaudio2_provider import DryStemSessionProcessor, XAudio2NamedPipeBridge


class LiveAsrSubtitleProvider(SubtitleProvider):
    """End-to-end Phase 1 + Phase 2 provider optimized for RTX 5070 Ti local play."""

    kind = ProviderKind.LIVE_ASR

    def __init__(
        self,
        config: AppConfig,
        glossary: NbaGlossary | None = None,
        audio_source: AudioSource | None = None,
        vad: VadDetectorProtocol | None = None,
        recognizer: OfflineAsrProtocol | None = None,
        translator: TextTranslatorProtocol | None = None,
    ) -> None:
        self.config = config
        self.glossary = glossary or NbaGlossary(config.resolved_glossary_path(), config.glossary)
        self._injected_audio = audio_source
        self._injected_vad = vad
        self._injected_recognizer = recognizer
        self._injected_translator = translator

        self._audio: AudioSource | None = None
        self._asr_engine: VadAsrEngine | None = None
        self._llama_server: ManagedLlamaServer | None = None
        self._translator_worker: TranslationWorker | None = None
        self._dry_cache: DryStemCache | None = None
        self._dry_processor: DryStemSessionProcessor | None = None
        self._xaudio2_bridge: XAudio2NamedPipeBridge | None = None
        self._xaudio2_connected = False
        self._connection_sinks: list[Callable[[bool], None]] = []
        self._parakeet_dir = None
        self._on_status: StatusCallback | None = None
        self._reload_lock = threading.Lock()
        self._reload_gen = 0
        self._last_hotwords_key: tuple[tuple[str, ...], tuple[str, ...]] | None = None
        self._wasapi_lock = threading.Lock()
        self._wasapi_running = False
        self._wasapi_debounce_gen = 0
        self._want_wasapi = False
        self._started = False

    def add_connection_sink(self, callback: Callable[[bool], None]) -> None:
        self._connection_sinks.append(callback)

    @property
    def xaudio2_connected(self) -> bool:
        return self._xaudio2_connected

    def dry_stem_cache_count(self) -> int:
        if self._dry_cache is None:
            return 0
        try:
            return self._dry_cache.count()
        except Exception:
            return 0

    def _start_wasapi_fallback(self) -> None:
        """Start WASAPI loopback capture only when XAudio2 dry stem is disconnected."""
        with self._wasapi_lock:
            if (
                not self._started
                or not self._want_wasapi
                or self._wasapi_running
                or self._xaudio2_connected
                or self._audio is None
            ):
                return

            def _feed_wasapi_if_needed(chunk: AudioChunk) -> None:
                if self._xaudio2_connected:
                    return
                if self._asr_engine is not None:
                    self._asr_engine.feed_chunk(chunk)

            try:
                self._audio.start(on_chunk=_feed_wasapi_if_needed, on_status=self._on_status)
                self._wasapi_running = True
            except Exception as exc:
                if self._on_status:
                    self._on_status(f"WASAPI 兜底监听启动跳过：{exc}")

    def _stop_wasapi_fallback(self) -> None:
        """Truly stop PyAudioWPatch WASAPI stream while XAudio2 is active (zero 31Hz CPU waste)."""
        with self._wasapi_lock:
            if not self._wasapi_running or self._audio is None:
                return
            try:
                self._audio.stop()
            except Exception:
                pass
            self._wasapi_running = False

    def set_wasapi_fallback_enabled(self, enabled: bool) -> None:
        """Live toggle allowing the user to forbid WASAPI system loopback (no other media captured)."""
        if self._injected_audio is not None:
            return
        self._want_wasapi = bool(enabled)
        if not enabled:
            self._stop_wasapi_fallback()
            if self._on_status:
                self._on_status("已切换为【仅 2K27 纯净干声模式】：已关闭系统扬声器回环，不再识别其他软件声音")
        elif self._started and not self._xaudio2_connected:
            if self._audio is None:
                try:
                    self._audio = create_audio_source(self.config.audio)
                except Exception:
                    return
            self._start_wasapi_fallback()
            if self._on_status:
                self._on_status("已开启 WASAPI 系统扬声器回环兜底（连上 2K27 干声后会自动休眠）")

    def _diagnose_missing_xaudio2_connection(self) -> str | None:
        """Inspect running NBA2K27.exe folder to explain why XAudio2 dry stem hasn't connected."""
        if sys.platform != "win32":
            return None
        try:
            from pathlib import Path
            import psutil

            target = (self.config.audio.target_process or "NBA2K27.exe").strip().lower()
            game_dir: Path | None = None
            for proc in psutil.process_iter(["name", "exe"]):
                try:
                    if (proc.info.get("name") or "").lower() == target:
                        exe_path = proc.info.get("exe")
                        if exe_path:
                            game_dir = Path(exe_path).parent
                        break
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            if game_dir is None:
                return None

            dll_path = game_dir / "data" / "xaudio2_9redist.dll"
            if dll_path.exists():
                size = dll_path.stat().st_size
                if size > 200_000:
                    return (
                        f"⚠️ 检测到 {self.config.audio.target_process} 正在运行，但 {dll_path.name} 体积为 {size // 1024} KB"
                        "（仍是官方原版，可能已被 Steam 更新覆盖或未安装桥接 DLL）！"
                        "请关闭游戏 → 点托盘「一键安装/升级干声桥接 DLL」→ 重启游戏，即可恢复 0.3s 纯净干声。"
                    )
            log_path = game_dir / "xaudio2_bridge.log"
            if log_path.exists():
                lines = [ln.strip() for ln in log_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
                if lines:
                    tail = " | ".join(lines[-2:])
                    return f"ℹ️ 检测到游戏已加载干声桥接但尚未连管，桥接日志末尾：{tail}"
            return (
                f"⚠️ 检测到 {self.config.audio.target_process} 正在运行但未生成 xaudio2_bridge.log，"
                "如游戏是在安装桥接 DLL 前启动的，请重启一次游戏即可生效。"
            )
        except Exception:
            return None

    def _effective_asr_threads(self) -> int:
        req = max(1, int(self.config.asr.num_threads))
        iso = max(0, int(self.config.asr.cpu_isolate_cores))
        if iso > 0:
            # Cap ONNX threads to isolated tail cores so old config.json (num_threads=6) never oversubscribes.
            return min(req, iso)
        return req

    def reload_hotwords_async(self, on_status: StatusCallback | None = None) -> None:
        """Rebuild Parakeet BPE hotwords in background (zero pause) when matchup teams change."""
        if (
            not self._started
            or self._injected_recognizer is not None
            or self._parakeet_dir is None
            or not self.config.asr.use_hotwords
        ):
            return
        hotwords_list = self.glossary.active_hotwords()
        if not hotwords_list:
            return
        teams_key = tuple(self.config.glossary.active_teams)
        hw_key = (teams_key, tuple(hotwords_list))
        status_cb = on_status or self._on_status
        with self._reload_lock:
            if hw_key == self._last_hotwords_key:
                return
            self._reload_gen += 1
            gen = self._reload_gen

        def _worker() -> None:
            old_rec = None
            try:
                hw_file = self.glossary.export_asr_hotwords(self._parakeet_dir / "active_hotwords.txt")
                new_rec = SherpaParakeetRecognizer(
                    model_dir=self._parakeet_dir,
                    num_threads=self._effective_asr_threads(),
                    hotwords_file=hw_file,
                    hotwords_score=self.config.asr.hotwords_score,
                    max_active_paths=self.config.asr.max_active_paths,
                    provider=self.config.asr.provider,
                )
                with self._reload_lock:
                    if gen != self._reload_gen or not self._started:
                        del new_rec
                        gc.collect()
                        return
                    if self._dry_processor is not None:
                        old_rec = self._dry_processor.recognizer
                        self._dry_processor.recognizer = new_rec
                    if self._asr_engine is not None:
                        if old_rec is None:
                            old_rec = self._asr_engine.recognizer
                        self._asr_engine.recognizer = new_rec
                    self._last_hotwords_key = hw_key
                # Release previous ONNX Runtime session & thread pool immediately so Game 2 never accumulates RAM/threads.
                del old_rec
                gc.collect()
                if status_cb:
                    teams = [self.glossary.team_display_name(c) for c in teams_key]
                    label = " vs ".join(teams) if teams else "全赛季"
                    status_cb(f"已动态聚焦 Parakeet 球星热词：{label}（{len(hotwords_list)} 词）")
            except Exception as exc:
                if status_cb:
                    status_cb(f"动态切换热词跳过：{exc}")

        threading.Thread(target=_worker, name="hotword-reloader", daemon=True).start()

    def start(
        self,
        on_subtitle: SubtitleCallback,
        on_status: StatusCallback | None = None,
    ) -> None:
        if self._started:
            return
        self._on_status = on_status

        from ..cpu_guard import apply_background_cpu_policy

        cpu_plan = apply_background_cpu_policy(self.config.asr.cpu_isolate_cores)
        if on_status and self._injected_audio is None:
            on_status(cpu_plan.describe())

        assets = AssetManager(self.config)
        paths = assets.resolve_paths()

        # 1. Prepare shared translator (either injected mock, built-in llama-server, or external OpenAI API).
        translator = self._injected_translator
        if translator is None:
            if self.config.translation.backend == "local_llama":
                if paths.llama_server_exe is None or not paths.llama_server_exe.exists():
                    raise FileNotFoundError(
                        "未找到内置 llama-server，请先运行下载命令：nba2k-subtitles download"
                    )
                if paths.llm_model_gguf is None or not paths.llm_model_gguf.exists():
                    raise FileNotFoundError(
                        "未找到本地翻译模型 (.gguf)，请先运行下载命令：nba2k-subtitles download"
                    )
                self._llama_server = ManagedLlamaServer(
                    executable=paths.llama_server_exe,
                    model_path=paths.llm_model_gguf,
                    config=self.config.translation,
                    cpu_isolate_cores=self.config.asr.cpu_isolate_cores,
                )
                base_url = self._llama_server.start(on_status=on_status)
            else:
                base_url = self.config.translation.api_base
            translator = NbaTranslator(
                base_url=base_url,
                config=self.config.translation,
                glossary=self.glossary,
            )

        # 2. Prepare shared Parakeet TDT recognizer (with active season / matchup BPE hotwords).
        recognizer = self._injected_recognizer
        if recognizer is None:
            if not (paths.parakeet_dir / "encoder.int8.onnx").exists():
                raise FileNotFoundError(
                    f"未找到 Parakeet 语音识别模型 ({paths.parakeet_dir})，请先运行：nba2k-subtitles download"
                )
            self._parakeet_dir = paths.parakeet_dir
            hotwords_file = None
            active_hw = self.glossary.active_hotwords()
            if self.config.asr.use_hotwords and active_hw:
                hotwords_file = self.glossary.export_asr_hotwords(paths.parakeet_dir / "active_hotwords.txt")
            eff_threads = self._effective_asr_threads()
            if on_status:
                seasons = ",".join(self.glossary.loaded_seasons) or "基础词典"
                on_status(
                    f"正在加载 Parakeet TDT 0.6B ASR 模型（provider={self.config.asr.provider} / beam={self.config.asr.max_active_paths}，赛季词库：{seasons}）..."
                )
            recognizer = SherpaParakeetRecognizer(
                model_dir=paths.parakeet_dir,
                num_threads=eff_threads,
                hotwords_file=hotwords_file,
                hotwords_score=self.config.asr.hotwords_score,
                max_active_paths=self.config.asr.max_active_paths,
                provider=self.config.asr.provider,
            )
            active_dev = getattr(recognizer, "active_provider", "cpu")
            fallback_err = getattr(recognizer, "cuda_fallback_error", "")
            if on_status:
                if fallback_err:
                    on_status(
                        f"⚠️ Parakeet CUDA 启动失败，已自动回落到 CPU {eff_threads} 线程（{fallback_err[:120]}）"
                    )
                elif active_dev == "cuda":
                    on_status("Parakeet 语音识别已运行在 RTX 显卡 (CUDA 加速模式，极低 CPU 占用)")
                else:
                    on_status(f"Parakeet 语音识别当前运行在 CPU {eff_threads} 线程（如需显卡加速可运行 Enable-GPU-ASR.bat）")
            if active_hw and getattr(recognizer, "hotwords_active", False):
                self._last_hotwords_key = (tuple(self.config.glossary.active_teams), tuple(active_hw))
            if on_status and getattr(recognizer, "hotwords_active", False):
                on_status(f"已启用 Parakeet BPE 球星热词偏置（{len(active_hw)} 词）")

        source_mode = (self.config.audio.source_mode or "auto").lower()
        want_xaudio2 = (
            self._injected_audio is None
            and sys.platform == "win32"
            and source_mode in ("auto", "xaudio2")
        )
        want_wasapi = self._injected_audio is not None or source_mode in ("auto", "wasapi")
        self._want_wasapi = want_wasapi
        self._started = True

        # 3. Start Phase 2 XAudio2 dry-stem named-pipe server + SQLite cache (Windows).
        if want_xaudio2:
            if self.config.audio.enable_dry_stem_cache:
                cache_path = self.config.resolved_data_dir() / "commentary_cache.sqlite3"
                self._dry_cache = DryStemCache(cache_path)
            self._dry_processor = DryStemSessionProcessor(
                audio_config=self.config.audio,
                recognizer=recognizer,
                translator=translator,
                glossary=self.glossary,
                cache=self._dry_cache,
                stale_drop_ms=self.config.translation.dry_stale_drop_ms,
            )
            self._dry_processor.start(on_subtitle=on_subtitle, on_status=on_status)

            def _on_conn_change(connected: bool) -> None:
                self._xaudio2_connected = connected
                with self._wasapi_lock:
                    self._wasapi_debounce_gen += 1
                    gen = self._wasapi_debounce_gen

                if connected:
                    # Truly stop WASAPI capture while XAudio2 dry-stem pipe is live!
                    threading.Thread(
                        target=self._stop_wasapi_fallback, name="wasapi-stopper", daemon=True
                    ).start()
                elif self._want_wasapi and self._injected_audio is None:
                    # Wait 2s before restarting WASAPI fallback in case game is only reconnecting.
                    def _delayed_fallback() -> None:
                        time.sleep(2.0)
                        with self._wasapi_lock:
                            if gen != self._wasapi_debounce_gen:
                                return
                        self._start_wasapi_fallback()

                    threading.Thread(
                        target=_delayed_fallback, name="wasapi-fallback-starter", daemon=True
                    ).start()

                for cb in list(self._connection_sinks):
                    try:
                        cb(connected)
                    except Exception:
                        pass

            self._xaudio2_bridge = XAudio2NamedPipeBridge(
                pipe_name=self.config.audio.xaudio2_pipe_name,
                processor=self._dry_processor,
                on_connection_change=_on_conn_change,
                on_status=on_status,
            )
            self._xaudio2_bridge.start()

        # 4. Prepare Phase 1 WASAPI loopback / WAV pipeline (only runs when XAudio2 is NOT connected).
        if want_wasapi:
            self._translator_worker = TranslationWorker(
                translator=translator,
                glossary=self.glossary,
                config=self.config.translation,
            )
            self._translator_worker.start(on_subtitle=on_subtitle, on_status=on_status)

            vad = self._injected_vad
            if vad is None:
                if not paths.vad_model.exists():
                    raise FileNotFoundError(
                        f"未找到 Silero VAD 模型 ({paths.vad_model})，请先运行：nba2k-subtitles download"
                    )
                if on_status:
                    on_status("正在加载 Silero VAD 语音检测模型...")
                vad = SherpaSileroVad(
                    model_path=paths.vad_model,
                    threshold=self.config.asr.vad_threshold,
                    sample_rate=self.config.audio.sample_rate,
                )

            self._asr_engine = VadAsrEngine(
                config=self.config.asr,
                vad=vad,
                recognizer=recognizer,
                sample_rate=self.config.audio.sample_rate,
            )
            self._asr_engine.start(
                on_utterance=self._translator_worker.submit,
                on_status=on_status,
            )

            self._audio = self._injected_audio or create_audio_source(self.config.audio)

            # If XAudio2 bridge is active, wait up to 1.5s for an already-running NBA 2K27
            # to handshake before opening WASAPI loopback (avoids startup race & idle capture).
            if want_xaudio2 and self._injected_audio is None:
                deadline = time.monotonic() + 1.5
                while not self._xaudio2_connected and time.monotonic() < deadline:
                    time.sleep(0.05)

            if not self._xaudio2_connected:
                self._start_wasapi_fallback()
        elif want_xaudio2 and self._injected_audio is None:
            deadline = time.monotonic() + 1.5
            while not self._xaudio2_connected and time.monotonic() < deadline:
                time.sleep(0.05)

        if want_xaudio2 and not self._xaudio2_connected and on_status:
            diag = self._diagnose_missing_xaudio2_connection()
            if diag:
                on_status(diag)

        if on_status:
            if want_xaudio2 and self._xaudio2_connected:
                cache_n = self.dry_stem_cache_count()
                on_status(
                    f"字幕就绪：已直接接管运行中 NBA 2K27 XAudio2 纯净干声（缓存 {cache_n} 条，WASAPI 已休眠）"
                )
            elif want_xaudio2 and want_wasapi:
                cache_n = self.dry_stem_cache_count()
                on_status(
                    f"字幕就绪：等待 XAudio2 纯净干声连接（缓存 {cache_n} 条；未连上干声前暂用系统扬声器回环，可在控制台勾选「仅收 2K27 纯净干声」禁录其他软件）"
                )
            elif want_xaudio2:
                cache_n = self.dry_stem_cache_count()
                on_status(f"字幕就绪：仅 XAudio2 纯净干声模式（缓存 {cache_n} 条，已禁录其他软件），启动离线 2K27 即自动连接")
            else:
                on_status("NBA 2K27 实时解说字幕已就绪，正在监听 WASAPI 音频...")

    def flush(self) -> None:
        if self._asr_engine is not None:
            self._asr_engine.flush()
        if self._dry_processor is not None:
            self._dry_processor.flush_all()

    def stop(self, drain: bool = False) -> None:
        self._started = False
        self._xaudio2_connected = False
        with self._wasapi_lock:
            self._wasapi_debounce_gen += 1
        if self._xaudio2_bridge is not None:
            try:
                self._xaudio2_bridge.stop()
            finally:
                self._xaudio2_bridge = None
        if self._dry_processor is not None:
            try:
                self._dry_processor.stop(drain=drain)
            finally:
                self._dry_processor = None
        if self._dry_cache is not None:
            try:
                self._dry_cache.close()
            finally:
                self._dry_cache = None
        self._stop_wasapi_fallback()
        self._audio = None
        if self._asr_engine is not None:
            try:
                self._asr_engine.stop()
            finally:
                self._asr_engine = None
        if self._translator_worker is not None:
            try:
                self._translator_worker.stop(drain=drain)
            finally:
                self._translator_worker = None
        if self._llama_server is not None:
            try:
                self._llama_server.stop()
            finally:
                self._llama_server = None
