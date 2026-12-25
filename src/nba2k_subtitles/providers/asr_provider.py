"""Phase 1 SubtitleProvider: WASAPI/WAV Audio -> Silero VAD -> Parakeet ASR -> Local LLM."""

from __future__ import annotations

from ..assets import AssetManager
from ..audio.capture import AudioSource, create_audio_source
from ..audio.vad_asr import (
    OfflineAsrProtocol,
    SherpaParakeetRecognizer,
    SherpaSileroVad,
    VadAsrEngine,
    VadDetectorProtocol,
)
from ..config import AppConfig
from ..glossary import NbaGlossary
from ..translate.llama_server import ManagedLlamaServer
from ..translate.translator import (
    NbaTranslator,
    TextTranslatorProtocol,
    TranslationWorker,
)
from ..types import (
    ProviderKind,
    StatusCallback,
    SubtitleCallback,
    SubtitleProvider,
)


class LiveAsrSubtitleProvider(SubtitleProvider):
    """End-to-end Phase 1 provider optimized for RTX 5070 Ti low-latency local play."""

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
        self._started = False

    def start(
        self,
        on_subtitle: SubtitleCallback,
        on_status: StatusCallback | None = None,
    ) -> None:
        if self._started:
            return
        assets = AssetManager(self.config)
        paths = assets.resolve_paths()

        # 1. Prepare translator (either injected mock, built-in llama-server, or external OpenAI API).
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
                )
                base_url = self._llama_server.start(on_status=on_status)
            else:
                base_url = self.config.translation.api_base
            translator = NbaTranslator(
                base_url=base_url,
                config=self.config.translation,
                glossary=self.glossary,
            )

        self._translator_worker = TranslationWorker(
            translator=translator,
            glossary=self.glossary,
            config=self.config.translation,
        )
        self._translator_worker.start(on_subtitle=on_subtitle, on_status=on_status)

        # 2. Prepare VAD + Parakeet ASR engine.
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

        recognizer = self._injected_recognizer
        if recognizer is None:
            if not (paths.parakeet_dir / "encoder.int8.onnx").exists():
                raise FileNotFoundError(
                    f"未找到 Parakeet 语音识别模型 ({paths.parakeet_dir})，请先运行：nba2k-subtitles download"
                )
            hotwords_file = None
            if self.config.asr.use_hotwords and self.glossary.hotwords:
                hotwords_file = self.glossary.export_asr_hotwords(paths.parakeet_dir / "active_hotwords.txt")
            if on_status:
                seasons = ",".join(self.glossary.loaded_seasons) or "基础词典"
                on_status(
                    f"正在加载 Parakeet TDT 0.6B ASR 模型（CPU {self.config.asr.num_threads} 线程，赛季词库：{seasons}）..."
                )
            recognizer = SherpaParakeetRecognizer(
                model_dir=paths.parakeet_dir,
                num_threads=self.config.asr.num_threads,
                hotwords_file=hotwords_file,
                hotwords_score=self.config.asr.hotwords_score,
            )
            if on_status and getattr(recognizer, "hotwords_active", False):
                on_status(f"已启用 Parakeet BPE 球星热词偏置（{len(self.glossary.hotwords)} 词）")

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

        # 3. Start audio source (WASAPI loopback or injected WAV file).
        self._audio = self._injected_audio or create_audio_source(self.config.audio)
        self._audio.start(
            on_chunk=self._asr_engine.feed_chunk,
            on_status=on_status,
        )
        self._started = True
        if on_status:
            on_status("NBA 2K27 实时解说字幕已就绪，正在监听音频...")

    def flush(self) -> None:
        if self._asr_engine is not None:
            self._asr_engine.flush()

    def stop(self, drain: bool = False) -> None:
        self._started = False
        if self._audio is not None:
            try:
                self._audio.stop()
            finally:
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
