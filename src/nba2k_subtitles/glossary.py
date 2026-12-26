"""NBA glossary engine: modular season rosters, ASR phonetic corrections, instant catchphrases, and BPE hotwords."""

from __future__ import annotations

import json
from pathlib import Path
import re

from .config import GlossaryConfig, project_root


_PUNCT_RE = re.compile(r"[^a-z0-9'\s-]+")
_SPACE_RE = re.compile(r"\s+")
_CLOCK_RE = re.compile(r"\b([1-9]|1[0-2])([0-5]\d)\s+(left|remaining|to go)\b", re.IGNORECASE)


def normalize_phrase(text: str) -> str:
    """Normalize English phrase for catchphrase lookup and cache keys."""
    cleaned = _PUNCT_RE.sub(" ", text.lower())
    return _SPACE_RE.sub(" ", cleaned).strip()


def rosters_dir() -> Path:
    """Return directory containing modular season roster JSON files (e.g. 2003_04.json)."""
    return project_root() / "data" / "rosters"


def list_available_season_packs() -> list[tuple[str, str]]:
    """Discover all available `(season_id, display_name)` packs in `data/rosters/`."""
    rdir = rosters_dir()
    if not rdir.is_dir():
        return []
    packs: list[tuple[str, str]] = []
    for p in sorted(rdir.glob("*.json")):
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            sid = str(raw.get("season") or p.stem)
            label = str(raw.get("display_name") or sid)
            packs.append((sid, label))
        except Exception:
            continue
    return packs


class NbaGlossary:
    """Fast regex-backed NBA entity matcher, phonetic corrector, and ASR hotword exporter.

    Loads the base `data/nba_glossary.json` plus any enabled modular season packs
    from `data/rosters/<season>.json` (e.g., `2003_04.json`), so new eras/seasons
    can be added simply by dropping a JSON roster file into `data/rosters/`.
    """

    def __init__(
        self,
        glossary_path: Path | None = None,
        config: GlossaryConfig | None = None,
    ) -> None:
        self.config = config or GlossaryConfig()
        self.terms: dict[str, str] = {}
        self.teams: dict[str, dict[str, object]] = {}
        self.team_rosters: dict[str, list[str]] = {}
        self._phonetic_raw: dict[str, str] = {}
        self.phonetic_corrections: list[tuple[re.Pattern[str], str]] = []
        self.catchphrases: dict[str, str] = {}
        self.hotwords: list[str] = []
        self._term_patterns: list[tuple[re.Pattern[str], str, str]] = []
        self._team_patterns: list[tuple[re.Pattern[str], str]] = []
        self.loaded_seasons: list[str] = []

        if glossary_path is not None and glossary_path.exists():
            self._load_file(glossary_path)
        self._load_season_packs()
        self._apply_user_overrides()
        self._compile_matchers()

    def _load_file(self, path: Path) -> None:
        raw = json.loads(path.read_text(encoding="utf-8"))

        active_teams = {t.upper() for t in self.config.active_teams}
        for abbr, info in raw.get("teams", {}).items():
            code = abbr.upper()
            zh = str(info["zh"])
            aliases = [str(a) for a in info.get("en", []) if str(a).strip()]
            self.teams[code] = {"zh": zh, "aliases": aliases}
            for alias in aliases:
                self.terms[alias] = zh
            if code in active_teams:
                self.terms[code] = zh

        for abbr, names in raw.get("team_rosters", {}).items():
            code = abbr.upper()
            roster = [str(n).strip() for n in names if str(n).strip()]
            if roster:
                self.team_rosters[code] = roster

        for en, zh in raw.get("players", {}).items():
            self.terms[str(en)] = str(zh)

        for en, zh in raw.get("terms", {}).items():
            self.terms[str(en)] = str(zh)

        for wrong, right in raw.get("phonetic_corrections", {}).items():
            self._phonetic_raw[str(wrong).lower()] = str(right)

        for phrase, zh in raw.get("catchphrases", {}).items():
            self.catchphrases[normalize_phrase(str(phrase))] = str(zh)

        for hw in raw.get("hotwords", []):
            val = str(hw).strip()
            if val and val not in self.hotwords:
                self.hotwords.append(val)

    def _load_season_packs(self) -> None:
        rdir = rosters_dir()
        if not rdir.is_dir():
            return
        for pack_id in self.config.season_packs:
            clean_id = pack_id.strip()
            if not clean_id:
                continue
            p = rdir / f"{clean_id}.json"
            if p.is_file():
                self._load_file(p)
                self.loaded_seasons.append(clean_id)

    def _apply_user_overrides(self) -> None:
        if self.config.mycareer_name_en.strip() and self.config.mycareer_name_zh.strip():
            en_name = self.config.mycareer_name_en.strip()
            self.terms[en_name] = self.config.mycareer_name_zh.strip()
            if en_name not in self.hotwords:
                self.hotwords.insert(0, en_name)
        for en, zh in self.config.custom_terms.items():
            if en.strip() and zh.strip():
                self.terms[en.strip()] = zh.strip()

    def _compile_matchers(self) -> None:
        self.phonetic_corrections = [
            (re.compile(rf"(?<!\w){re.escape(wrong)}(?!\w)", re.IGNORECASE), right)
            for wrong, right in sorted(self._phonetic_raw.items(), key=lambda kv: len(kv[0]), reverse=True)
        ]
        # Longest terms first so "Tracy McGrady" matches before "McGrady".
        items = sorted(self.terms.items(), key=lambda kv: len(kv[0]), reverse=True)
        self._term_patterns = [
            (re.compile(rf"(?<!\w){re.escape(en)}(?!\w)", re.IGNORECASE), en, zh)
            for en, zh in items
        ]
        # Normalized exact entity lookup ("MP", "LeBron James", "Cleveland Cavaliers", etc.)
        # for 0ms translation of bare PA/DJ player announcements without LLM hallucination.
        self._exact_entities: dict[str, str] = {}
        for en, zh in self.terms.items():
            key = normalize_phrase(en)
            if key:
                self._exact_entities[key] = zh

        # Team detection patterns (prefer season-specific era franchises like SEA/NJN/NOH over modern overlaps).
        alias_pairs: list[tuple[str, str]] = []
        era_codes = set(self.team_rosters.keys()) if self.team_rosters else set()
        for code, info in self.teams.items():
            # When a classic season pack is loaded (e.g. 2003_04 has NOH/SEA/NJN), avoid matching
            # overlapping modern city aliases (NOP/OKC/BKN) against classic cities like "New Orleans".
            if era_codes and code in ("NOP", "OKC", "BKN") and code not in era_codes:
                aliases = [a for a in info.get("aliases", []) if a not in ("New Orleans", "Nets")]
            else:
                aliases = list(info.get("aliases", []))
            for alias in aliases:
                if len(alias) >= 3:
                    alias_pairs.append((alias, code))
        alias_pairs.sort(key=lambda kv: len(kv[0]), reverse=True)
        self._team_patterns = [
            (re.compile(rf"(?<!\w){re.escape(alias)}(?!\w)", re.IGNORECASE), code)
            for alias, code in alias_pairs
        ]

    def list_teams(self) -> list[tuple[str, str]]:
        """Return sorted `(abbr, zh_name)` list of available teams for the active season."""
        era_codes = set(self.team_rosters.keys())
        codes = list(self.teams.keys())
        if era_codes:
            # Put active era teams first (excluding modern replacements like OKC/BKN/NOP unless selected).
            ordered = sorted(c for c in codes if c in era_codes)
            extra = sorted(c for c in codes if c not in era_codes and c not in ("OKC", "BKN", "NOP"))
            codes = ordered + extra
        else:
            codes = sorted(codes)
        return [(c, str(self.teams[c]["zh"])) for c in codes if c in self.teams]

    def team_display_name(self, abbr: str) -> str:
        code = abbr.strip().upper()
        info = self.teams.get(code)
        return str(info["zh"]) if info else code

    def detect_teams_in_text(self, text: str) -> list[str]:
        """Return deduplicated NBA team codes mentioned in `text`, ordered by appearance."""
        if not text:
            return []
        hits: list[tuple[int, str]] = []
        seen_spans: list[tuple[int, int]] = []
        for pat, code in self._team_patterns:
            m = pat.search(text)
            if not m:
                continue
            s, e = m.span()
            if any(not (e <= ps or s >= pe) for ps, pe in seen_spans):
                continue
            seen_spans.append((s, e))
            hits.append((s, code))
        hits.sort(key=lambda kv: kv[0])
        ordered: list[str] = []
        for _, code in hits:
            if code not in ordered:
                ordered.append(code)
        return ordered

    def set_active_teams(self, team_codes: list[str]) -> list[str]:
        """Set the 1-2 active playing teams and prioritize their rosters for ASR/LLM."""
        cleaned: list[str] = []
        for c in team_codes:
            code = c.strip().upper()
            if code and code in self.teams and code not in cleaned:
                cleaned.append(code)
        self.config.active_teams = cleaned
        for code in cleaned:
            self.terms[code] = str(self.teams[code]["zh"])
        self._compile_matchers()
        return cleaned

    def active_hotwords(self) -> list[str]:
        """Return focused BPE hotwords: active 2 teams' full rosters when set, else full season list."""
        active = [c.upper() for c in self.config.active_teams if c.strip()]
        focused: list[str] = []
        if self.config.mycareer_name_en.strip():
            focused.append(self.config.mycareer_name_en.strip())

        matched_any_roster = False
        for code in active:
            info = self.teams.get(code)
            if info:
                for alias in info.get("aliases", []):
                    if alias not in focused:
                        focused.append(alias)
            roster = self.team_rosters.get(code, [])
            if roster:
                matched_any_roster = True
                for name in roster:
                    if name not in focused:
                        focused.append(name)

        if matched_any_roster:
            for commentator in ("Kevin Harlan", "Clark Kellogg", "Greg Anthony", "David Aldridge"):
                if commentator not in focused:
                    focused.append(commentator)
            return focused
        return list(self.hotwords)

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

    def lookup_exact_entity(self, text: str) -> str | None:
        """Return an exact Chinese name when the entire utterance is a single known player/team/term."""
        norm = normalize_phrase(text)
        if not norm:
            return None
        hit = self._exact_entities.get(norm)
        if hit is not None:
            return hit
        if norm.startswith("the "):
            return self._exact_entities.get(norm[4:].strip())
        return None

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

    def export_asr_hotwords(self, output_path: Path, limit: int = 240) -> Path:
        """Write active matchup (or full season) player/commentator names as a sherpa-onnx hotwords file."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        seen: set[str] = set()
        lines: list[str] = []
        for phrase in self.active_hotwords():
            clean = " ".join(phrase.replace("'", "").split())
            if not clean or len(clean) < 2:
                continue
            key = clean.lower()
            if key in seen:
                continue
            seen.add(key)
            lines.append(clean)
            if len(lines) >= limit:
                break
        output_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return output_path

    def set_mycareer_name(self, name_en: str, name_zh: str) -> None:
        """Dynamically update custom MyCareer player name."""
        self.config.mycareer_name_en = name_en.strip()
        self.config.mycareer_name_zh = name_zh.strip()
        self._apply_user_overrides()
        self._compile_matchers()
