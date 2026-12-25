"""Core data types and dual-engine provider interfaces.

Designed so Phase 1 (low-latency local ASR + NBA-specialized LLM translation)
and Phase 2 (Veyra-style audfprint audio fingerprint SQLite lookup) share the
exact same SubtitleEvent contract and HUD presenter.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Callable


class ProviderKind(str, Enum):
    """Origin of a subtitle cue, used for hybrid arbitration and HUD styling."""

    FINGERPRINT = "fingerprint"    # Exact cached / pre-translated lookup (0ms)
    XAUDIO2_DRY = "xaudio2_dry"    # Phase 2: direct zero-noise XAudio2 dry stem
    LIVE_ASR = "live_asr"          # Phase 1: WASAPI loopback VAD + ASR + local LLM
    SYSTEM = "system"              # Status / diagnostic notification


class SubtitleChannel(str, Enum):
    """Logical HUD lane for a subtitle cue."""

    COMMENTARY = "commentary"      # Broadcast commentary booth (S8 / WASAPI)
    PA_DJ = "pa"                   # Arena PA announcer / DJ (S5)


class DisplayMode(str, Enum):
    """Subtitle rendering mode (default is Chinese-only per user preference)."""

    CHINESE_ONLY = "zh"
    BILINGUAL = "bilingual"
    ENGLISH_ONLY = "en"


@dataclass(frozen=True)
class LatencyMetrics:
    """Per-utterance timing breakdown in milliseconds."""

    buf_ms: float = 0.0
    vad_wait_ms: float = 0.0
    asr_ms: float = 0.0
    translate_ms: float = 0.0
    total_ms: float = 0.0
    cache_hit: bool = False


@dataclass(frozen=True)
class SubtitleEvent:
    """Immutable subtitle payload delivered to HUD / WebSocket / CLI sinks."""

    utterance_id: int
    original: str
    translation: str
    provider: ProviderKind = ProviderKind.LIVE_ASR
    channel: SubtitleChannel = SubtitleChannel.COMMENTARY
    speaker: str = ""
    is_draft: bool = False
    created_at: float = field(default_factory=time.monotonic)
    speech_end_at: float = field(default_factory=time.monotonic)
    display_seconds: float = 4.5
    metrics: LatencyMetrics = field(default_factory=LatencyMetrics)

    @property
    def has_text(self) -> bool:
        return bool(self.translation.strip() or self.original.strip())


@dataclass(frozen=True)
class AudioChunk:
    """Mono float32 PCM chunk resampled to target_sr (16 kHz for ASR)."""

    samples: object  # numpy.ndarray float32 1-D
    sample_rate: int
    timestamp: float  # monotonic seconds at end of chunk


@dataclass(frozen=True)
class RecognizedUtterance:
    """Output of VAD + ASR before translation."""

    utterance_id: int
    text: str
    speech_start_at: float
    speech_end_at: float
    asr_ms: float
    vad_wait_ms: float
    buf_ms: float = 0.0
    is_draft: bool = False


SubtitleCallback = Callable[[SubtitleEvent], None]
StatusCallback = Callable[[str], None]


class SubtitleProvider(ABC):
    """Abstract provider shared by Phase 1 Live ASR and Phase 2 Dry-Stem/Fingerprint engine."""

    kind: ProviderKind

    @abstractmethod
    def start(
        self,
        on_subtitle: SubtitleCallback,
        on_status: StatusCallback | None = None,
    ) -> None:
        """Start processing audio and emitting SubtitleEvents."""

    @abstractmethod
    def stop(self) -> None:
        """Cleanly stop background workers and release resources."""


class HybridArbiter:
    """Arbitrates between Phase 2 exact/dry-stem cues and Phase 1 WASAPI Live ASR.

    When a Phase 2 commentary cue (FINGERPRINT or XAUDIO2_DRY) is active, noisy
    WASAPI LIVE_ASR emissions are suppressed for `hold_seconds`. Arena PA/DJ
    cues run on their own HUD lane and never suppress commentary.
    """

    def __init__(self, hold_seconds: float = 2.5) -> None:
        self.hold_seconds = hold_seconds
        self._fingerprint_until: float = 0.0

    def accept(self, event: SubtitleEvent, now: float | None = None) -> bool:
        ts = time.monotonic() if now is None else now
        if event.channel == SubtitleChannel.PA_DJ:
            return True
        if event.provider in (ProviderKind.FINGERPRINT, ProviderKind.XAUDIO2_DRY):
            self._fingerprint_until = max(self._fingerprint_until, ts + self.hold_seconds)
            return True
        if event.provider == ProviderKind.SYSTEM:
            return True
        # LIVE_ASR: allow only when Phase 2 engine does not hold lock.
        return ts >= self._fingerprint_until

    def reset(self) -> None:
        self._fingerprint_until = 0.0
