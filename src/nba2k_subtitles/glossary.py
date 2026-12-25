"""NBA glossary engine: phonetic post-correction, instant catchphrases, and dynamic prompt hints."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Iterable

from .config import GlossaryConfig


_PUNCT_RE = re.compile(r"[^a-z0-9'\s-]+")
_SPACE_RE = re.compile(r"\s+")
_CLOCK_RE = re.compile(r"\b([1-9]|1[0-2])([0-5]\d)\s+(left|remaining|to go)\b", re.IGNORECASE)


def normalize_phrase(text: str) -> str:
    """Normalize English phrase for catchphrase lookup and cache keys."""
    cleaned = _PUNCT_RE.sub(" ", text.lower())
    return _SPACE_RE.sub(" ", cleaned).strip()


class NbaGlossary:
    """Fast regex-backed NBA entity matcher and ASR phonetic corrector.

    Instead of dumping hundreds of names into every LLM prompt (which increases
    TTFT and hurts small-model accuracy), `match_terms` scans the recognized
    utterance in <0.5 ms and injects only the 1-6 terms actually mentioned.
    """

    def __init__(
        self,
        glossary_path: Path | None = None,
        config: GlossaryConfig | None = None,
    ) -> None:
        self.config = config or GlossaryConfig()
        self.terms: dict[str, str] = {}
        self.phonetic_corrections: list[tuple[re.Pattern[str], str]] = []
        self.catchphrases: dict[str, str] = {}
        self._term_patterns: list[tuple[re.Pattern[str], str, str]] = []

        if glossary_path is not None and glossary_path.exists():
            self._load_file(glossary_path)
        self._apply_user_overrides()
        self._compile_matchers()

    def _load_file(self, path: Path) -> None:
        raw = json.loads(path.read_text(encoding="utf-8"))

        active_teams = {t.upper() for t in self.config.active_teams}
        for abbr, info in raw.get("teams", {}).items():
            zh = str(info["zh"])
            for alias in info.get("en", []):
                # Keep all teams available; active teams simply rank earlier if needed.
                self.terms[str(alias)] = zh
            if abbr.upper() in active_teams:
                self.terms[abbr.upper()] = zh

        for en, zh in raw.get("players", {}).items():
            self.terms[str(en)] = str(zh)

        for en, zh in raw.get("terms", {}).items():
            self.terms[str(en)] = str(zh)

        for wrong, right in sorted(
            raw.get("phonetic_corrections", {}).items(),
            key=lambda kv: len(kv[0]),
            reverse=True,
        ):
            pat = re.compile(rf"(?<!\w){re.escape(str(wrong))}(?!\w)", re.IGNORECASE)
            self.phonetic_corrections.append((pat, str(right)))

        for phrase, zh in raw.get("catchphrases", {}).items():
            self.catchphrases[normalize_phrase(str(phrase))] = str(zh)

    def _apply_user_overrides(self) -> None:
        if self.config.mycareer_name_en.strip() and self.config.mycareer_name_zh.strip():
            self.terms[self.config.mycareer_name_en.strip()] = self.config.mycareer_name_zh.strip()
        for en, zh in self.config.custom_terms.items():
            if en.strip() and zh.strip():
                self.terms[en.strip()] = zh.strip()

    def _compile_matchers(self) -> None:
        # Longest terms first so "LeBron James" matches before "LeBron" and "pick-and-roll" before "pick".
        items = sorted(self.terms.items(), key=lambda kv: len(kv[0]), reverse=True)
        self._term_patterns = [
            (re.compile(rf"(?<!\w){re.escape(en)}(?!\w)", re.IGNORECASE), en, zh)
            for en, zh in items
        ]

    def correct_asr_text(self, text: str) -> str:
        """Apply phonetic post-corrections and NBA game-clock normalization."""
        corrected = text.strip()
        if not corrected:
            return ""
        for pat, replacement in self.phonetic_corrections:
            corrected = pat.sub(replacement, corrected)
        corrected = _CLOCK_RE.sub(r"\1:\2 \3", corrected)
        return _SPACE_RE.sub(" ", corrected).strip()

    def lookup_catchphrase(self, text: str) -> str | None:
        """Return an instant zero-latency Chinese translation for iconic short calls."""
        norm = normalize_phrase(text)
        if not norm:
            return None
        return self.catchphrases.get(norm)

    def match_terms(self, text: str, limit: int = 8) -> list[tuple[str, str]]:
        """Extract only the NBA names/terms present in `text` for compact LLM prompting."""
        if not text:
            return []
        matched: list[tuple[str, str]] = []
        seen_spans: list[tuple[int, int]] = []
        seen_keys: set[str] = set()

        for pat, en, zh in self._term_patterns:
            m = pat.search(text)
            if not m:
                continue
            start, end = m.span()
            if any(not (end <= s or start >= e) for s, e in seen_spans):
                continue
            key = en.lower()
            if key in seen_keys:
                continue
            seen_keys.add(key)
            seen_spans.append((start, end))
            matched.append((en, zh))
            if len(matched) >= limit:
                break
        return matched

    def format_prompt_hints(self, text: str, limit: int = 8) -> str:
        """Format matched glossary pairs into a compact inline hint string."""
        pairs = self.match_terms(text, limit=limit)
        if not pairs:
            return ""
        return "、".join(f"{en}={zh}" for en, zh in pairs)

    def set_mycareer_name(self, name_en: str, name_zh: str) -> None:
        """Dynamically update custom MyCareer player name."""
        self.config.mycareer_name_en = name_en.strip()
        self.config.mycareer_name_zh = name_zh.strip()
        self._apply_user_overrides()
        self._compile_matchers()
