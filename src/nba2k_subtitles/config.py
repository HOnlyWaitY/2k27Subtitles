"""Configuration management with RTX 5070 Ti + Chinese-only sensible defaults."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
from typing import Any

from .types import DisplayMode


def project_root() -> Path:
    """Locate repository/app root containing data/nba_glossary.json and portable models/."""
    return Path(__file__).resolve().parents[2]


def default_data_dir() -> Path:
    """Return persistent model/runtime directory (portable `<app_dir>/models` by default, off C: drive)."""
    env = os.environ.get("NBA2K_SUBTITLES_DATA_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return project_root() / "models"


@dataclass
class AudioConfig:
    """Audio capture settings."""

    # Target process name for Windows WASAPI process loopback (empty = default speaker loopback).
    target_process: str = "NBA2K27.exe"
    # Optional explicit device id ("loopback:3" or integer index). Empty = auto default speaker loopback.
    device: str = ""
    # Prefer process-isolated loopback on Windows 10 20348+ / Windows 11 before falling back to system loopback.
    prefer_process_loopback: bool = True
    # Resample target rate required by Silero VAD & Parakeet TDT.
    sample_rate: int = 16000
    # Center-channel weighted downmix for 5.1/7.1 game audio (inspired by Veyra fingerprint.py).
    center_weighted_mix: bool = True
    # Audio block size in milliseconds.
    chunk_ms: int = 32
    # Phase 2 audio source mode: "auto" (prefer XAudio2 dry-stem bridge, auto-fallback WASAPI),
    # "xaudio2" (dry-stem bridge only), or "wasapi" (Phase 1 speaker loopback only).
    source_mode: str = "auto"
    # Enable Arena PA / DJ subtitles from XAudio2 S5 submix in a separate HUD lane.
    enable_pa_channel: bool = True
    # Windows Named Pipe endpoint shared with tools/xaudio2_bridge/xaudio2_9redist.dll.
    xaudio2_pipe_name: str = r"\\.\pipe\nba2k27_commentary_pcm"
    # Persist recognized dry-stem translations in local SQLite for 0ms repeat lookups.
    enable_dry_stem_cache: bool = True


@dataclass
class AsrConfig:
    """Low-latency VAD + Parakeet TDT ASR settings with adaptive noise floor & BPE hotwords."""

    model_id: str = "parakeet-tdt-0.6b-v2-int8"
    # Execution provider for sherpa-onnx Parakeet ASR: default "cpu" (int8 model is CPU dynamic-quantized; zero VRAM).
    provider: str = "cpu"
    # CPU threads when Parakeet runs on CPU (CUDA mode forces 1 lightweight thread).
    num_threads: int = 4
    # Pin subtitle app to the last N logical CPU cores (0 = off; avoid throttling CUDA/LLM latency).
    cpu_isolate_cores: int = 0
    # Enable native sherpa-onnx Parakeet BPE hotword biasing (loaded from active season roster).
    use_hotwords: bool = True
    hotwords_score: float = 1.6
    # Beam width for hotword modified_beam_search (2 halves decoder CPU spikes while keeping full BPE hotword bias).
    max_active_paths: int = 2
    # Silero VAD threshold (works alongside adaptive noise floor so crowd beds don't stall VAD).
    vad_threshold: float = 0.45
    # Clean end-of-sentence pause (ms).
    min_silence_ms: int = 220
    # Minimum speech length to send to ASR (ms).
    min_speech_ms: int = 240
    # After 1.9s of continuous speech, split on any brief natural pause (~128ms) or relative energy dip.
    soft_split_ms: int = 1900
    # Cap monologue buffering at 2.9s (cuts felt latency from ~4.4s down to ~2.2s while preserving trough cuts).
    max_utterance_ms: int = 2900
    # Lookback window (ms) to find the quietest natural word gap instead of chopping mid-word.
    cut_lookback_ms: int = 900
    # Overlap kept across splits (ms) to protect boundary consonants.
    split_overlap_ms: int = 128
    # Minimum RMS energy in dBFS before feeding VAD.
    noise_gate_db: float = -60.0
    # Adaptive noise floor margin (dB): frames within this margin of rolling arena noise bed count as quiet.
    adaptive_noise_margin_db: float = 5.5
    # Emit early English draft text while speaker is still talking (useful if bilingual mode is on).
    enable_draft_preview: bool = False
    draft_interval_ms: int = 850


@dataclass
class TranslationConfig:
    """Built-in local llama.cpp server + NBA translation settings."""

    # "local_llama" uses built-in managed llama-server; "openai_compatible" connects to an external URL.
    backend: str = "local_llama"
    # Default model preset: "qwen2.5-3b-q4" (~45ms/line) or "qwen2.5-7b-q4" (~110ms/line, best accuracy on 5070 Ti),
    # or "qwen2.5-1.5b-q4" (lightest).
    model_preset: str = "qwen2.5-3b-q4"
    # Runtime flavor for managed llama.cpp: "vulkan" (single ~30MB zip, zero CUDA toolkit needed, fast on 5070 Ti),
    # "cuda12" (NVIDIA CUDA 12.4), or "cpu".
    runtime_backend: str = "vulkan"
    # Offload all layers to GPU (~2.1GB VRAM for 3B Q4, ~4.7GB for 7B Q4; lower to 20-24 on 7B if VRAM is tight).
    gpu_layers: int = 99
    # Single-sentence NBA translation needs <220 tokens; 512 keeps KV-cache & compute scratch VRAM lean.
    context_size: int = 512
    # Host/port for managed llama-server (port 0 = auto pick free local port).
    host: str = "127.0.0.1"
    port: int = 0
    # External OpenAI-compatible settings (only used if backend == "openai_compatible").
    api_base: str = "http://127.0.0.1:11434/v1"
    api_model: str = "qwen2.5:3b"
    api_key: str = ""
    # Request timeout (seconds). Warmup eliminates cold-start timeouts.
    timeout_s: float = 8.0
    # Drop queued WASAPI utterances older than this age (ms) so subtitles never lag behind live play.
    stale_drop_ms: int = 2200
    # Drop queued Phase 2 dry-stem clips older than this age (ms) so a temporary GPU hiccup never snowballs.
    dry_stale_drop_ms: int = 4000
    # Maximum queued utterances waiting for translation (2 keeps back-to-back split halves intact).
    max_queue_size: int = 2
    # Keep context_turns=0: prevents local 3B/7B models from re-translating previous plays & cuts LLM latency ~40%!
    context_turns: int = 0
    # Cache size for repeated NBA 2K catchphrases.
    cache_size: int = 512


@dataclass
class GlossaryConfig:
    """NBA terminology, modular season rosters & MyCareer personalization."""

    glossary_path: str = ""
    # Active modular season roster packs under `data/rosters/<pack>.json` (e.g. ["2003_04"]).
    season_packs: list[str] = field(default_factory=lambda: ["2003_04"])
    # User's MyCareer custom player name, e.g. {"en": "MP", "zh": "主角"} or {"en": "Lin", "zh": "林"}
    mycareer_name_en: str = "MP"
    mycareer_name_zh: str = "MP"
    # Optional active teams to prioritize in glossary matching, e.g. ["CLE", "ORL"].
    active_teams: list[str] = field(default_factory=list)
    # Custom user overrides: {"English Phrase": "中文译名"}
    custom_terms: dict[str, str] = field(default_factory=dict)


@dataclass
class HudConfig:
    """Veyra-inspired translucent floating overlay settings."""

    # Default pure Chinese per user request.
    display_mode: str = DisplayMode.CHINESE_ONLY.value
    font_family: str = "Microsoft YaHei UI"
    font_size: int = 26
    # Backdrop opacity 0.0 - 1.0 (Veyra uses ~0.60 dark translucent card).
    background_opacity: float = 0.62
    # Left NBA accent bar color.
    accent_color: str = "#F59E0B"
    text_color: str = "#FAFAFA"
    secondary_color: str = "#D4D4D8"
    # Position as fraction of screen (0.5 = horizontally centered, 0.80 = cleanly above scoreboard).
    anchor_x: float = 0.50
    anchor_y: float = 0.80
    # Wide single-line ceiling so Chinese subtitles never wrap awkwardly.
    max_width: int = 1360
    # Show tiny subtle latency badge (e.g., "0.6s") in corner for tuning.
    show_latency_badge: bool = True
    # Click-through locked by default so mouse never gets caught while playing.
    click_through: bool = True
    # Also run lightweight local web overlay (for OBS Browser Source, inspired by Veyra web.py).
    enable_web_overlay: bool = True
    web_overlay_port: int = 8765
    # Global hotkey label for toggling visibility.
    toggle_hotkey: str = "F9"
    # Separate upper HUD lane for Arena PA / DJ (S5) so it never collides with commentary (S8).
    show_pa_hud: bool = True
    pa_accent_color: str = "#38BDF8"
    pa_anchor_x: float = 0.50
    pa_anchor_y: float = 0.14
    pa_font_size: int = 22
    # Automatically split per-game commentary logs and auto-detect teams from broadcast intro & PA.
    auto_match_session: bool = True
    # Open the Match Control Console window automatically when launching the HUD app.
    open_console_on_start: bool = True


@dataclass
class AppConfig:
    """Top-level configuration."""

    data_dir: str = field(default_factory=lambda: str(default_data_dir()))
    prefer_china_mirrors: bool = True
    audio: AudioConfig = field(default_factory=AudioConfig)
    asr: AsrConfig = field(default_factory=AsrConfig)
    translation: TranslationConfig = field(default_factory=TranslationConfig)
    glossary: GlossaryConfig = field(default_factory=GlossaryConfig)
    hud: HudConfig = field(default_factory=HudConfig)
    # Phase 2 extension slot: optional path to Veyra-compatible GameSub SQLite/fingerprint manifest.
    fingerprint_manifest: str = ""

    def resolved_data_dir(self) -> Path:
        return Path(self.data_dir).expanduser().resolve()

    def resolved_glossary_path(self) -> Path:
        if self.glossary.glossary_path:
            return Path(self.glossary.glossary_path).expanduser().resolve()
        candidate = project_root() / "data" / "nba_glossary.json"
        if candidate.exists():
            return candidate
        return Path(__file__).resolve().parent / "nba_glossary.json"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | None = None) -> "AppConfig":
        if path is None or not path.exists():
            return cls()
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "AppConfig":
        cfg = cls()
        if "data_dir" in raw and raw["data_dir"]:
            cfg.data_dir = str(raw["data_dir"])
        if "prefer_china_mirrors" in raw:
            cfg.prefer_china_mirrors = bool(raw["prefer_china_mirrors"])
        if "fingerprint_manifest" in raw:
            cfg.fingerprint_manifest = str(raw["fingerprint_manifest"])

        for section_name, section_cls in (
            ("audio", AudioConfig),
            ("asr", AsrConfig),
            ("translation", TranslationConfig),
            ("glossary", GlossaryConfig),
            ("hud", HudConfig),
        ):
            section_data = raw.get(section_name)
            if isinstance(section_data, dict):
                valid_keys = set(section_cls.__dataclass_fields__.keys())
                filtered = {k: v for k, v in section_data.items() if k in valid_keys}
                setattr(cfg, section_name, section_cls(**filtered))
        return cfg
