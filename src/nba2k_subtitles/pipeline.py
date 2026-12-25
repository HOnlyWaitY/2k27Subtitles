"""High-level SubtitlePipeline orchestrator with HybridArbiter and latency telemetry."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
import statistics
import threading

from .config import AppConfig
from .glossary import NbaGlossary
from .providers.asr_provider import LiveAsrSubtitleProvider
from .providers.fingerprint_stub import FingerprintSubtitleProvider
from .types import (
    HybridArbiter,
    StatusCallback,
    SubtitleCallback,
    SubtitleEvent,
    SubtitleProvider,
)


@dataclass(frozen=True)
class PipelineStats:
    """Rolling performance statistics for latency inspection."""

    total_events: int
    cache_hits: int
    median_total_ms: float
    p95_total_ms: float
    median_asr_ms: float
    median_translate_ms: float


class SubtitlePipeline:
    """Coordinates one or more SubtitleProviders and broadcasts cues to UI/Web/CLI sinks."""

    def __init__(
        self,
        config: AppConfig,
        glossary: NbaGlossary | None = None,
        primary_provider: SubtitleProvider | None = None,
        fingerprint_provider: SubtitleProvider | None = None,
    ) -> None:
        self.config = config
        self.glossary = glossary or NbaGlossary(config.resolved_glossary_path(), config.glossary)
        self.arbiter = HybridArbiter(hold_seconds=2.5)
        self.primary_provider = primary_provider or LiveAsrSubtitleProvider(config, glossary=self.glossary)
        self.fingerprint_provider = fingerprint_provider
        if self.fingerprint_provider is None and config.fingerprint_manifest:
            self.fingerprint_provider = FingerprintSubtitleProvider(Path(config.fingerprint_manifest))

        self._lock = threading.Lock()
        self._subtitle_sinks: list[SubtitleCallback] = []
        self._status_sinks: list[StatusCallback] = []
        self._lat_total: deque[float] = deque(maxlen=128)
        self._lat_asr: deque[float] = deque(maxlen=128)
        self._lat_translate: deque[float] = deque(maxlen=128)
        self._total_events = 0
        self._cache_hits = 0
        self._running = False

    def add_subtitle_sink(self, callback: SubtitleCallback) -> None:
        with self._lock:
            self._subtitle_sinks.append(callback)

    def add_status_sink(self, callback: StatusCallback) -> None:
        with self._lock:
            self._status_sinks.append(callback)

    def start(self) -> None:
        if self._running:
            return
        self.arbiter.reset()
        if self.fingerprint_provider is not None:
            self.fingerprint_provider.start(
                on_subtitle=self._handle_subtitle,
                on_status=self._handle_status,
            )
        self.primary_provider.start(
            on_subtitle=self._handle_subtitle,
            on_status=self._handle_status,
        )
        self._running = True

    def stop(self, drain: bool = False) -> None:
        self._running = False
        if self.fingerprint_provider is not None:
            self.fingerprint_provider.stop()
        if isinstance(self.primary_provider, LiveAsrSubtitleProvider):
            self.primary_provider.stop(drain=drain)
        else:
            self.primary_provider.stop()

    def _handle_subtitle(self, event: SubtitleEvent) -> None:
        if not event.has_text:
            return
        if not self.arbiter.accept(event):
            return
        with self._lock:
            if not event.is_draft:
                self._total_events += 1
                if event.metrics.cache_hit:
                    self._cache_hits += 1
                self._lat_total.append(event.metrics.total_ms)
                self._lat_asr.append(event.metrics.asr_ms)
                self._lat_translate.append(event.metrics.translate_ms)
            sinks = list(self._subtitle_sinks)
        for cb in sinks:
            try:
                cb(event)
            except Exception:
                pass

    def _handle_status(self, message: str) -> None:
        with self._lock:
            sinks = list(self._status_sinks)
        for cb in sinks:
            try:
                cb(message)
            except Exception:
                pass

    def stats(self) -> PipelineStats:
        with self._lock:
            totals = sorted(self._lat_total)
            asrs = list(self._lat_asr)
            trans = list(self._lat_translate)
            n = len(totals)
            p95 = totals[min(n - 1, int(n * 0.95))] if n else 0.0
            return PipelineStats(
                total_events=self._total_events,
                cache_hits=self._cache_hits,
                median_total_ms=round(statistics.median(totals), 1) if totals else 0.0,
                p95_total_ms=round(p95, 1),
                median_asr_ms=round(statistics.median(asrs), 1) if asrs else 0.0,
                median_translate_ms=round(statistics.median(trans), 1) if trans else 0.0,
            )
