"""Per-game commentary log manager with manual matchup selection & zero-click auto-detection.

Each NBA 2K27 game gets its own clean, self-contained commentary + PA/DJ log file under
`<project_root>/logs/games/`, e.g.:
  `logs/games/2026-12-26_1145_活塞_vs_骑士.log`

Supports two seamless modes:
1. Manual pre-game setup via the Match Console:
   Pick Home & Away teams -> clicks "开始新比赛" -> creates a new per-game log file
   and immediately focuses Parakeet BPE hotwords + glossary on those exact 2 rosters.
2. Zero-click automatic mode (enabled by default):
   - Auto-starts a new per-game log when gameplay begins (or when a new broadcast intro
     like "Welcome everyone to the NBA on 2K" fires after >= 25 commentary cues, or
     after an XAudio2 disconnect/reconnect between games).
   - Auto-detects the two playing teams from pre-game PA & broadcast intro lines,
     automatically renames the active game log file to include both team names, updates
     the Match Console UI, and focuses Parakeet BPE hotwords on both teams!
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import re
import statistics
import threading
from typing import Callable

from .config import AppConfig, project_root
from .glossary import NbaGlossary
from .types import ProviderKind, SubtitleChannel, SubtitleEvent

_BROADCAST_INTRO_RE = re.compile(
    r"(?:welcome\s+everyone.*?(?:nba\s+on\s+2k|2k\s+sports)|hi\s+and\s+welcome\s+everyone\s+here\s+on\s+2k)",
    re.IGNORECASE,
)
_PREGAME_MATCHUP_RE = re.compile(
    r"(?:we'll\s+see\s+the|we've\s+got\s+the|taking\s+on\s+the|going\s+up\s+against|fans|ball\b|timeout)",
    re.IGNORECASE,
)
_SAFE_FILENAME_RE = re.compile(r'[<>:"/\\|?*\s]+')


def _sanitize_name(raw: str) -> str:
    cleaned = _SAFE_FILENAME_RE.sub("_", raw.strip()).strip("_.")
    return cleaned or "NBA"


@dataclass(frozen=True)
class MatchSessionSnapshot:
    """Immutable view of the current match session for the Match Console UI."""

    active: bool
    home_team: str
    away_team: str
    home_label: str
    away_label: str
    source: str  # "manual" | "auto" | "idle"
    teams_locked: bool
    started_at: str
    log_path: Path | None
    sub_count: int
    pa_count: int
    cache_hits: int
    median_total_ms: float
    game_seq: int = 0

    @property
    def matchup_title(self) -> str:
        if self.home_label and self.away_label:
            return f"{self.away_label} @ {self.home_label}"
        if self.home_label:
            return f"{self.home_label}（等待客队识别）"
        if self.away_label:
            return f"{self.away_label}（等待主队识别）"
        return "自动识别对阵中..." if self.active else "未开始（开打后自动新建单局日志）"


class MatchSessionManager:
    """Manages per-game commentary logs, auto-detection of new games & teams, and live stats."""

    def __init__(
        self,
        config: AppConfig,
        glossary: NbaGlossary,
        games_dir: Path | None = None,
        on_teams_changed: Callable[[list[str]], None] | None = None,
        on_session_changed: Callable[[MatchSessionSnapshot], None] | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> None:
        self.config = config
        self.glossary = glossary
        self.games_dir = Path(games_dir) if games_dir is not None else (project_root() / "logs" / "games")
        self.games_dir.mkdir(parents=True, exist_ok=True)
        self._on_teams_changed = on_teams_changed
        self._on_session_changed = on_session_changed
        self._on_status = on_status

        self._lock = threading.Lock()
        self._active = False
        self._game_seq = 0
        self._home_team = ""
        self._away_team = ""
        self._source = "idle"
        self._teams_locked = False
        self._started_dt: datetime | None = None
        self._log_path: Path | None = None
        self._sub_count = 0
        self._pa_count = 0
        self._cache_hits = 0
        self._fresh_totals_ms: list[float] = []
        self._team_votes: Counter[str] = Counter()
        self._home_hint_votes: Counter[str] = Counter()

    def set_callbacks(
        self,
        on_teams_changed: Callable[[list[str]], None] | None = None,
        on_session_changed: Callable[[MatchSessionSnapshot], None] | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> None:
        with self._lock:
            if on_teams_changed is not None:
                self._on_teams_changed = on_teams_changed
            if on_session_changed is not None:
                self._on_session_changed = on_session_changed
            if on_status is not None:
                self._on_status = on_status

    def snapshot(self) -> MatchSessionSnapshot:
        with self._lock:
            return self._snapshot_locked()

    def _snapshot_locked(self) -> MatchSessionSnapshot:
        home_lbl = self.glossary.team_display_name(self._home_team) if self._home_team else ""
        away_lbl = self.glossary.team_display_name(self._away_team) if self._away_team else ""
        med = round(statistics.median(self._fresh_totals_ms), 1) if self._fresh_totals_ms else 0.0
        return MatchSessionSnapshot(
            active=self._active,
            home_team=self._home_team,
            away_team=self._away_team,
            home_label=home_lbl,
            away_label=away_lbl,
            source=self._source,
            teams_locked=self._teams_locked,
            started_at=self._started_dt.strftime("%Y-%m-%d %H:%M:%S") if self._started_dt else "",
            log_path=self._log_path,
            sub_count=self._sub_count,
            pa_count=self._pa_count,
            cache_hits=self._cache_hits,
            median_total_ms=med,
            game_seq=self._game_seq,
        )

    def _build_log_path_locked(self, dt: datetime, home: str, away: str) -> Path:
        self.games_dir.mkdir(parents=True, exist_ok=True)
        stamp = dt.strftime("%Y-%m-%d_%H%M%S")
        if home and away:
            h_lbl = _sanitize_name(self.glossary.team_display_name(home))
            a_lbl = _sanitize_name(self.glossary.team_display_name(away))
            stem = f"{stamp}_{a_lbl}_vs_{h_lbl}"
        elif home or away:
            lbl = _sanitize_name(self.glossary.team_display_name(home or away))
            stem = f"{stamp}_{lbl}_单局"
        else:
            stem = f"{stamp}_自动识别对阵"
        candidate = self.games_dir / f"{stem}.log"
        suffix = 2
        while candidate.exists() and candidate != self._log_path:
            candidate = self.games_dir / f"{stem}_{suffix}.log"
            suffix += 1
        return candidate

    def _write_line_locked(self, line: str) -> None:
        if self._log_path is None:
            return
        try:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            with self._log_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except Exception:
            pass

    def _finalize_locked(self, reason: str) -> bool:
        """Finalize active match and reset team lock/votes back to auto-detect ready state.

        Returns True if active teams were cleared from a previously set matchup.
        """
        had_teams = bool(self._home_team or self._away_team or self.config.glossary.active_teams)
        if self._active:
            total = self._sub_count + self._pa_count
            if total > 0 and self._log_path is not None:
                hit_pct = (self._cache_hits * 100.0 / total) if total else 0.0
                med = statistics.median(self._fresh_totals_ms) if self._fresh_totals_ms else 0.0
                now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                self._write_line_locked("")
                self._write_line_locked("=" * 60)
                self._write_line_locked(f"结束时间: {now_str} ({reason})")
                self._write_line_locked(
                    f"本局统计: 解说 {self._sub_count} 条 | 现场DJ {self._pa_count} 条 | "
                    f"缓存命中 {self._cache_hits} ({hit_pct:.1f}%) | 新句中位延迟 {med:.0f} ms"
                )
                self._write_line_locked("=" * 60)
        self._active = False
        self._source = "idle"
        self._home_team = ""
        self._away_team = ""
        self._teams_locked = False
        self._team_votes.clear()
        self._home_hint_votes.clear()
        self.glossary.set_active_teams([])
        return had_teams

    def start_match(
        self,
        home_team: str = "",
        away_team: str = "",
        *,
        source: str = "manual",
        now: datetime | None = None,
    ) -> MatchSessionSnapshot:
        """Start a brand-new per-game log session (finalizing any previous active game)."""
        home = home_team.strip().upper()
        away = away_team.strip().upper()
        if home and home == away:
            away = ""
        dt = now or datetime.now()

        teams_to_apply: list[str] = [t for t in (home, away) if t]
        notify_teams = False
        status_msg = ""

        with self._lock:
            if self._active and (self._sub_count + self._pa_count) > 0:
                self._finalize_locked("开始新比赛")

            self._active = True
            self._game_seq += 1
            self._home_team = home
            self._away_team = away
            self._source = source
            self._teams_locked = bool(home and away)
            self._started_dt = dt
            self._sub_count = 0
            self._pa_count = 0
            self._cache_hits = 0
            self._fresh_totals_ms = []
            self._team_votes.clear()
            self._home_hint_votes.clear()
            self._log_path = self._build_log_path_locked(dt, home, away)

            seasons = ",".join(self.glossary.loaded_seasons) or "基础词典"
            matchup_text = (
                f"{self.glossary.team_display_name(away)} @ {self.glossary.team_display_name(home)}"
                if (home and away)
                else (
                    self.glossary.team_display_name(home or away)
                    if (home or away)
                    else "待自动识别"
                )
            )
            mode_label = "手动设定" if source == "manual" else "自动开启"
            self._write_line_locked("=" * 60)
            self._write_line_locked("NBA 2K27 单局解说与现场DJ字幕日志")
            self._write_line_locked(f"开始时间: {dt.strftime('%Y-%m-%d %H:%M:%S')} ({mode_label})")
            self._write_line_locked(f"比赛对阵: {matchup_text}")
            self._write_line_locked(
                f"赛季词库: {seasons} | 翻译模型: {self.config.translation.model_preset}"
            )
            self._write_line_locked("=" * 60)

            if teams_to_apply:
                self.glossary.set_active_teams(teams_to_apply)
                notify_teams = True
                status_msg = f"已开启新比赛日志：{self._log_path.name}（聚焦双队热词：{matchup_text}）"
            else:
                status_msg = f"已自动创建新比赛日志：{self._log_path.name}（等待识别对阵球队）"

            snap = self._snapshot_locked()
            teams_cb = self._on_teams_changed
            sess_cb = self._on_session_changed
            status_cb = self._on_status

        if notify_teams and teams_cb is not None:
            try:
                teams_cb(teams_to_apply)
            except Exception:
                pass
        if status_cb is not None and status_msg:
            try:
                status_cb(status_msg)
            except Exception:
                pass
        if sess_cb is not None:
            try:
                sess_cb(snap)
            except Exception:
                pass
        return snap

    def end_match(self, reason: str = "手动结束本局") -> MatchSessionSnapshot:
        """Finalize the current game log, write summary stats, and reset back to auto-detect."""
        with self._lock:
            had_teams = self._finalize_locked(reason)
            snap = self._snapshot_locked()
            teams_cb = self._on_teams_changed
            sess_cb = self._on_session_changed
            status_cb = self._on_status

        if had_teams and teams_cb is not None:
            try:
                teams_cb([])
            except Exception:
                pass
        if status_cb is not None:
            try:
                status_cb(f"本局解说日志已保存（{reason}），已复位为自动识别下一局对阵")
            except Exception:
                pass
        if sess_cb is not None:
            try:
                sess_cb(snap)
            except Exception:
                pass
        return snap

    def on_xaudio2_connection_change(self, connected: bool) -> None:
        """Automatically finalize an ended game when NBA 2K27 disconnects XAudio2."""
        if connected:
            return
        if not self.config.hud.auto_match_session:
            return
        should_end = False
        with self._lock:
            if self._active and (self._sub_count + self._pa_count) >= 10:
                should_end = True
        if should_end:
            self.end_match(reason="游戏断开连接，自动归档本局")

    def _try_auto_detect_teams_locked(self, event: SubtitleEvent) -> tuple[bool, list[str], str]:
        """Vote on team mentions in early game lines; lock & rename log file once 2 teams are clear."""
        if self._teams_locked or not self.config.hud.auto_match_session:
            return False, [], ""

        detected = self.glossary.detect_teams_in_text(event.original)
        if not detected:
            return False, [], ""

        is_pa = event.channel == SubtitleChannel.PA_DJ
        is_matchup_hint = bool(_PREGAME_MATCHUP_RE.search(event.original))
        weight = 2 if is_pa else (3 if is_matchup_hint else 1)
        for code in detected:
            self._team_votes[code] += weight
            # Home-arena PA promos ("Piston fans", "visit the ticket booth", "dancers") strongly mark Home team.
            if is_pa and any(k in event.original.lower() for k in ("fans", "ticket", "dancer", "giveaway", "mascot", "your ")):
                self._home_hint_votes[code] += 3

        # If user manually picked one team already, keep it fixed and only detect the opponent.
        existing = [t for t in (self._home_team, self._away_team) if t]
        for ex in existing:
            self._team_votes[ex] = max(self._team_votes[ex], 10)

        top = [code for code, score in self._team_votes.most_common(4) if score >= 2]
        if len(top) < 2:
            return False, [], ""

        team_a, team_b = top[0], top[1]
        if self._home_team:
            home = self._home_team
            away = team_b if team_a == home else team_a
        elif self._away_team:
            away = self._away_team
            home = team_b if team_a == away else team_a
        else:
            # Prefer whichever team has stronger home-PA signals as home team.
            if self._home_hint_votes[team_b] > self._home_hint_votes[team_a]:
                home, away = team_b, team_a
            else:
                home, away = team_a, team_b

        self._home_team = home
        self._away_team = away
        self._teams_locked = True

        # Rename the live game log file cleanly to include the detected matchup!
        if self._log_path is not None and self._started_dt is not None:
            new_path = self._build_log_path_locked(self._started_dt, home, away)
            if new_path != self._log_path:
                try:
                    if self._log_path.exists():
                        self._log_path.rename(new_path)
                    self._log_path = new_path
                except OSError:
                    pass

        matchup_label = (
            f"{self.glossary.team_display_name(away)} @ {self.glossary.team_display_name(home)}"
        )
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._write_line_locked(
            f"[{ts}] [INFO] 自动识别本局对阵：{matchup_label}（已切换双队聚焦热词）"
        )
        active = self.glossary.set_active_teams([home, away])
        msg = f"自动识别对阵：{matchup_label} -> 日志已命名为 {self._log_path.name if self._log_path else ''}"
        return True, active, msg

    def record_event(self, event: SubtitleEvent) -> MatchSessionSnapshot | None:
        """Record a finalized commentary/PA cue into the current per-game log file."""
        if event.is_draft or event.utterance_id == 0:
            return None

        auto_enabled = self.config.hud.auto_match_session
        need_auto_start = False
        is_new_game_intro = (
            auto_enabled
            and event.channel == SubtitleChannel.COMMENTARY
            and bool(_BROADCAST_INTRO_RE.search(event.original))
        )

        with self._lock:
            if not self._active:
                if not auto_enabled:
                    return None
                need_auto_start = True
            elif is_new_game_intro and self._sub_count >= 25:
                # A brand-new broadcast intro after >= 25 cues means Game 2 just started!
                need_auto_start = True

        if need_auto_start:
            self.start_match(home_team="", away_team="", source="auto")

        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        level = "PA" if event.channel == SubtitleChannel.PA_DJ else "SUB"
        m = event.metrics
        src_tag = ""
        if event.provider == ProviderKind.FINGERPRINT or m.cache_hit:
            src_tag = "[CACHE] "
        elif event.provider == ProviderKind.XAUDIO2_DRY:
            src_tag = "[XAUDIO2] "

        log_line = (
            f"[{ts}] [{level}] #{event.utterance_id} "
            f"BUF={m.buf_ms:.0f}ms VAD={m.vad_wait_ms:.0f}ms ASR={m.asr_ms:.0f}ms "
            f"LLM={m.translate_ms:.0f}ms 总计={m.total_ms:.0f}ms "
            f"{src_tag}| 中: {event.translation} | 英: {event.original}"
        )

        locked_now = False
        new_teams: list[str] = []
        status_msg = ""

        with self._lock:
            if not self._active:
                return None
            self._write_line_locked(log_line)
            if event.channel == SubtitleChannel.PA_DJ:
                self._pa_count += 1
            else:
                self._sub_count += 1
            if m.cache_hit or event.provider == ProviderKind.FINGERPRINT:
                self._cache_hits += 1
            elif m.total_ms > 0:
                self._fresh_totals_ms.append(float(m.total_ms))

            locked_now, new_teams, status_msg = self._try_auto_detect_teams_locked(event)
            snap = self._snapshot_locked()
            teams_cb = self._on_teams_changed
            sess_cb = self._on_session_changed
            status_cb = self._on_status

        if locked_now and teams_cb is not None:
            try:
                teams_cb(new_teams)
            except Exception:
                pass
        if status_msg and status_cb is not None:
            try:
                status_cb(status_msg)
            except Exception:
                pass
        if sess_cb is not None:
            try:
                sess_cb(snap)
            except Exception:
                pass
        return snap
