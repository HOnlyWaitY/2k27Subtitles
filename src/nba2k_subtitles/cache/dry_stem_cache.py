"""Persistent SQLite dry-stem audio hash cache for 0ms repeat subtitle lookups.

Because XAudio2.9 delivers 100% crowd-free, noise-free mono PCM stems from NBA 2K27
(`S8` commentary and `S5` arena PA/DJ), repeated voice clips produce bit-identical
(or gain-scaled identical) waveforms. Computing both an exact trimmed PCM16 SHA-256
and a volume-invariant normalized 4 kHz quantized SHA-256 allows instant (<0.2 ms)
lookup of previously translated lines across games and sessions.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import sqlite3
import threading
import time

import numpy as np


@dataclass(frozen=True)
class DryStemCacheEntry:
    """Cached recognition + Chinese translation for an exact dry-stem clip."""

    exact_hash: str
    norm_hash: str
    channel: str
    duration_ms: int
    english: str
    chinese: str
    hit_count: int


def trim_dry_silence(
    samples_16k: np.ndarray,
    threshold: float = 0.004,
    pad_samples: int = 320,  # 20 ms at 16 kHz
) -> np.ndarray:
    """Trim leading and trailing digital silence from a clean dry stem."""
    arr = np.asarray(samples_16k, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr
    active = np.flatnonzero(np.abs(arr) >= threshold)
    if active.size == 0:
        return np.empty(0, dtype=np.float32)
    start = max(0, int(active[0]) - pad_samples)
    end = min(arr.size, int(active[-1]) + 1 + pad_samples)
    return arr[start:end]


def compute_dry_stem_hashes(samples_16k: np.ndarray) -> tuple[str, str]:
    """Return `(exact_hash, norm_hash)` for a clean 16 kHz mono dry-stem clip.

    - `exact_hash`: SHA-256 over trimmed 16-bit PCM (bit-exact match).
    - `norm_hash`: Volume-invariant SHA-256 over peak-normalized, relative-trimmed
      4 kHz 6-bit quantized waveform (survives in-game volume slider gain scaling).
    """
    arr = np.asarray(samples_16k, dtype=np.float32).reshape(-1)
    trimmed = trim_dry_silence(arr)
    if trimmed.size < 320:  # < 20 ms of actual speech
        return "", ""

    pcm16 = np.clip(np.round(trimmed * 32767.0), -32768, 32767).astype("<i2")
    exact_hash = hashlib.sha256(pcm16.tobytes()).hexdigest()

    peak = float(np.max(np.abs(arr)))
    if peak < 1e-5:
        return exact_hash, exact_hash

    # Normalize BEFORE trimming with a relative threshold so gain scaling
    # produces identical start/end sample boundaries and identical decimation phase.
    norm_full = arr / peak
    norm_trimmed = trim_dry_silence(norm_full, threshold=0.015, pad_samples=320)
    if norm_trimmed.size < 320:
        norm_trimmed = trimmed / peak

    # Decimate 4:1 (16 kHz -> 4 kHz) via box averaging for robustness to minor resampling jitter.
    n4 = (norm_trimmed.size // 4) * 4
    if n4 >= 4:
        dec = norm_trimmed[:n4].reshape(-1, 4).mean(axis=1)
    else:
        dec = norm_trimmed
    quant = np.clip(np.round(dec * 31.0), -32, 31).astype(np.int8)
    # Include coarse length bucket (~50ms resolution) so prefixes cannot collide with longer clips.
    len_bucket = int(round(norm_trimmed.size / 800.0))
    h = hashlib.sha256()
    h.update(f"v1:{len_bucket}:".encode("ascii"))
    h.update(quant.tobytes())
    norm_hash = h.hexdigest()
    return exact_hash, norm_hash


class DryStemCache:
    """Thread-safe SQLite WAL store mapping dry-stem audio hashes to Chinese subtitles."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            timeout=5.0,
        )
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS dry_stem_cache (
                exact_hash TEXT PRIMARY KEY,
                norm_hash TEXT NOT NULL,
                channel TEXT NOT NULL,
                duration_ms INTEGER NOT NULL,
                english TEXT NOT NULL,
                chinese TEXT NOT NULL,
                hit_count INTEGER NOT NULL DEFAULT 1,
                created_at REAL NOT NULL,
                last_used_at REAL NOT NULL
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_dry_stem_norm ON dry_stem_cache(norm_hash, channel)"
        )
        self._conn.commit()

    def lookup(self, exact_hash: str, norm_hash: str, channel: str) -> DryStemCacheEntry | None:
        if not exact_hash and not norm_hash:
            return None
        now = time.time()
        with self._lock:
            row = None
            if exact_hash:
                row = self._conn.execute(
                    """
                    SELECT exact_hash, norm_hash, channel, duration_ms, english, chinese, hit_count
                    FROM dry_stem_cache
                    WHERE exact_hash = ? AND channel = ?
                    """,
                    (exact_hash, channel),
                ).fetchone()
            if row is None and norm_hash:
                row = self._conn.execute(
                    """
                    SELECT exact_hash, norm_hash, channel, duration_ms, english, chinese, hit_count
                    FROM dry_stem_cache
                    WHERE norm_hash = ? AND channel = ?
                    ORDER BY hit_count DESC
                    LIMIT 1
                    """,
                    (norm_hash, channel),
                ).fetchone()
            if row is None:
                return None

            new_hits = int(row[6]) + 1
            self._conn.execute(
                "UPDATE dry_stem_cache SET hit_count = ?, last_used_at = ? WHERE exact_hash = ?",
                (new_hits, now, row[0]),
            )
            self._conn.commit()
            return DryStemCacheEntry(
                exact_hash=str(row[0]),
                norm_hash=str(row[1]),
                channel=str(row[2]),
                duration_ms=int(row[3]),
                english=str(row[4]),
                chinese=str(row[5]),
                hit_count=new_hits,
            )

    def store(
        self,
        exact_hash: str,
        norm_hash: str,
        channel: str,
        duration_ms: int,
        english: str,
        chinese: str,
    ) -> None:
        if not exact_hash or not chinese.strip():
            return
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO dry_stem_cache
                    (exact_hash, norm_hash, channel, duration_ms, english, chinese, hit_count, created_at, last_used_at)
                VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)
                ON CONFLICT(exact_hash) DO UPDATE SET
                    english = excluded.english,
                    chinese = excluded.chinese,
                    hit_count = dry_stem_cache.hit_count + 1,
                    last_used_at = excluded.last_used_at
                """,
                (exact_hash, norm_hash or exact_hash, channel, int(duration_ms), english, chinese, now, now),
            )
            self._conn.commit()

    def count(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM dry_stem_cache").fetchone()
            return int(row[0]) if row else 0

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass
