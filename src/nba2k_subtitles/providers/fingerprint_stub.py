"""Phase 2 extension interface: Veyra-NRVideo compatible audio fingerprint lookup provider.

When unpacked NBA 2K27 commentary audio + curated SQLite subtitles become
available, drop the `audfprint` landmark index + SQLite tables matching Veyra's
`GameSub` schema here:
    tracks(n INTEGER PRIMARY KEY, id TEXT UNIQUE, title TEXT, duration REAL)
    subtitle_cue(audio_id TEXT, a REAL, b REAL, src TEXT, zh TEXT, speaker TEXT)

Because `SubtitlePipeline` routes events through `HybridArbiter`, any locked
fingerprint match automatically takes precedence over Phase 1 Live ASR with
zero translation latency, while unindexed / short spliced play-by-play lines
fall back seamlessly to Live ASR.
"""

from __future__ import annotations

from pathlib import Path

from ..types import ProviderKind, StatusCallback, SubtitleCallback, SubtitleProvider


class FingerprintSubtitleProvider(SubtitleProvider):
    """Placeholder provider for Phase 2 Veyra-style audfprint SQLite lookup."""

    kind = ProviderKind.FINGERPRINT

    def __init__(self, manifest_path: Path) -> None:
        self.manifest_path = Path(manifest_path)

    def start(
        self,
        on_subtitle: SubtitleCallback,
        on_status: StatusCallback | None = None,
    ) -> None:
        if on_status:
            on_status(
                f"检测到指纹库清单 ({self.manifest_path})；第二阶段声学指纹查表引擎待接入，当前自动使用实时 ASR。"
            )

    def stop(self) -> None:
        return None
