"""Subtitle providers (Phase 1 Live ASR + Phase 2 Fingerprint stub)."""

from .asr_provider import LiveAsrSubtitleProvider
from .fingerprint_stub import FingerprintSubtitleProvider

__all__ = ["LiveAsrSubtitleProvider", "FingerprintSubtitleProvider"]
