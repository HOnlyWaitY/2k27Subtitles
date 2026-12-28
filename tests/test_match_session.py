"""Unit tests for MatchSessionManager (per-game logs, auto team detection, game rollover) and Pistons/Cavs glossary."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from nba2k_subtitles.config import AppConfig, GlossaryConfig
from nba2k_subtitles.glossary import NbaGlossary
from nba2k_subtitles.session import MatchSessionManager
from nba2k_subtitles.types import (
    LatencyMetrics,
    ProviderKind,
    SubtitleChannel,
    SubtitleEvent,
)


def _make_glossary() -> NbaGlossary:
    repo_glossary = Path(__file__).resolve().parents[1] / "data" / "nba_glossary.json"
    return NbaGlossary(repo_glossary, GlossaryConfig(season_packs=["2003_04"]))


def test_pistons_cavs_phonetic_fixes_and_focused_hotwords() -> None:
    g = _make_glossary()
    assert g.correct_asr_text("Pastoral Corp.") == "pass to Okur."
    assert g.correct_asr_text("Over McGinnis.") == "Over McInnis."
    assert g.correct_asr_text("Wall is covering.") == "Wallace covering."
    assert g.correct_asr_text("The Pestons of") == "The Pistons of"
    assert g.correct_asr_text("MPs checked in.") == "MP's checked in."
    assert g.lookup_catchphrase("Plenty of space.") == "空间非常大！"
    assert g.lookup_exact_entity("Wallace") == "华莱士"
    assert g.lookup_exact_entity("Kevin") == "凯文"

    # Team detection
    assert g.detect_teams_in_text("In this game, we'll see the Detroit Pistons.") == ["DET"]
    assert g.detect_teams_in_text("And tonight, we've got the Seattle SuperSonics taking on the Cleveland Cavaliers.") == [
        "SEA",
        "CLE",
    ]

    # Focusing active teams narrows BPE hotwords tightly to those 2 rosters
    g.set_active_teams(["DET", "CLE"])
    hw = g.active_hotwords()
    assert "Chauncey Billups" in hw
    assert "Ben Wallace" in hw
    assert "LeBron James" in hw
    assert "Zydrunas Ilgauskas" in hw
    # Unrelated teams are NOT diluting BPE hotwords when 2 teams are locked
    assert "Dirk Nowitzki" not in hw
    assert "Yao Ming" not in hw


def test_manual_match_session_creates_dedicated_log_and_summary(tmp_path: Path) -> None:
    cfg = AppConfig()
    g = _make_glossary()
    team_updates: list[list[str]] = []
    mgr = MatchSessionManager(
        cfg,
        g,
        games_dir=tmp_path / "games",
        on_teams_changed=team_updates.append,
    )

    snap = mgr.start_match(
        home_team="DET",
        away_team="CLE",
        source="manual",
        now=datetime(2026, 12, 26, 11, 0, 0),
    )
    assert snap.active is True
    assert snap.teams_locked is True
    assert snap.home_team == "DET"
    assert snap.away_team == "CLE"
    assert snap.log_path is not None
    assert snap.log_path.exists()
    assert "骑士_vs_活塞" in snap.log_path.name
    assert team_updates == [["DET", "CLE"]]

    mgr.record_event(
        SubtitleEvent(
            utterance_id=100001,
            original="Now here's LeBron.",
            translation="现在是詹姆斯。",
            provider=ProviderKind.XAUDIO2_DRY,
            channel=SubtitleChannel.COMMENTARY,
            metrics=LatencyMetrics(buf_ms=1380, asr_ms=220, translate_ms=130, total_ms=350),
        )
    )
    mgr.record_event(
        SubtitleEvent(
            utterance_id=100002,
            original="Pistons basketball!",
            translation="活塞篮球！",
            provider=ProviderKind.FINGERPRINT,
            channel=SubtitleChannel.PA_DJ,
            metrics=LatencyMetrics(buf_ms=1500, total_ms=1, cache_hit=True),
        )
    )

    end_snap = mgr.end_match(reason="测试结束")
    assert end_snap.active is False
    content = snap.log_path.read_text(encoding="utf-8")
    assert "比赛对阵: 骑士 @ 活塞" in content
    assert "[SUB] #100001" in content
    assert "[PA] #100002" in content
    assert "解说 1 条 | 现场DJ 1 条 | 缓存命中 1 (50.0%)" in content


def test_auto_match_detection_renames_log_and_rolls_over_next_game(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.hud.auto_match_session = True
    g = _make_glossary()
    team_updates: list[list[str]] = []
    mgr = MatchSessionManager(
        cfg,
        g,
        games_dir=tmp_path / "games",
        on_teams_changed=team_updates.append,
    )

    # Real pre-game PA + intro sequence from Pistons vs Cavaliers
    mgr.record_event(
        SubtitleEvent(
            utterance_id=1,
            original="Piston fans, visit the ticket booth.",
            translation="活塞球迷，请到售票处购票。",
            provider=ProviderKind.XAUDIO2_DRY,
            channel=SubtitleChannel.PA_DJ,
        )
    )
    first_path = mgr.snapshot().log_path
    assert first_path is not None
    assert "自动识别对阵" in first_path.name

    mgr.record_event(
        SubtitleEvent(
            utterance_id=2,
            original="Hi and welcome everyone here on 2K Sports. Can't wait to get some NBA action going.",
            translation="各位观众大家好，2K体育欢迎你们。",
            provider=ProviderKind.XAUDIO2_DRY,
            channel=SubtitleChannel.COMMENTARY,
        )
    )
    mgr.record_event(
        SubtitleEvent(
            utterance_id=3,
            original="In this game, we'll see the Detroit Pistons.",
            translation="这场比赛是底特律活塞的比赛。",
            provider=ProviderKind.XAUDIO2_DRY,
            channel=SubtitleChannel.COMMENTARY,
        )
    )
    mgr.record_event(
        SubtitleEvent(
            utterance_id=4,
            original="the Cleveland Cavaliers.",
            translation="克利夫兰骑士。",
            provider=ProviderKind.XAUDIO2_DRY,
            channel=SubtitleChannel.COMMENTARY,
        )
    )
    mgr.record_event(
        SubtitleEvent(
            utterance_id=5,
            original="Cavaliers ball!",
            translation="骑士队球权！",
            provider=ProviderKind.XAUDIO2_DRY,
            channel=SubtitleChannel.PA_DJ,
        )
    )

    snap1 = mgr.snapshot()
    assert snap1.teams_locked is True
    # Home-arena PA promo ("Piston fans, visit the ticket booth") identifies DET as Home, CLE as Away!
    assert snap1.home_team == "DET"
    assert snap1.away_team == "CLE"
    assert snap1.log_path is not None
    assert "骑士_vs_活塞" in snap1.log_path.name
    assert snap1.log_path.exists()
    assert not first_path.exists()  # Renamed cleanly in place!
    assert team_updates == [["DET", "CLE"]]

    # Simulate >= 25 commentary cues in Game 1
    for i in range(6, 35):
        mgr.record_event(
            SubtitleEvent(
                utterance_id=i,
                original="Hamilton knocks down the mid-range jumper.",
                translation="汉密尔顿中距离跳投命中。",
                provider=ProviderKind.XAUDIO2_DRY,
                channel=SubtitleChannel.COMMENTARY,
            )
        )

    game1_path = mgr.snapshot().log_path

    # Now Game 2 broadcast intro arrives -> MUST auto-rollover into a brand-new separate log file!
    mgr.record_event(
        SubtitleEvent(
            utterance_id=100,
            original="Welcome everyone to the NBA on 2K Sports.",
            translation="欢迎各位收看2K体育带来的NBA赛事。",
            provider=ProviderKind.XAUDIO2_DRY,
            channel=SubtitleChannel.COMMENTARY,
        )
    )
    snap2 = mgr.snapshot()
    assert snap2.log_path is not None
    assert snap2.log_path != game1_path
    assert snap2.sub_count == 1
    assert "本局统计:" in game1_path.read_text(encoding="utf-8")

    # Verify 2 distinct game log files exist on disk
    all_logs = list((tmp_path / "games").glob("*.log"))
    assert len(all_logs) == 2


def test_end_match_resets_to_auto_detect_for_game2(tmp_path: Path) -> None:
    """Clicking '结束本局' must clear locked teams so Game 2 returns cleanly to auto-detect."""
    cfg = AppConfig()
    cfg.hud.auto_match_session = True
    g = _make_glossary()
    team_updates: list[list[str]] = []
    mgr = MatchSessionManager(
        cfg,
        g,
        games_dir=tmp_path / "games",
        on_teams_changed=team_updates.append,
    )

    # Game 1: Lakers @ Cavaliers locked manually
    snap1 = mgr.start_match(home_team="CLE", away_team="LAL", source="manual")
    assert snap1.active is True
    assert snap1.teams_locked is True
    assert snap1.game_seq == 1
    assert g.config.active_teams == ["CLE", "LAL"]

    # User clicks "结束本局"
    ended = mgr.end_match(reason="控制台手动结束")
    assert ended.active is False
    assert ended.teams_locked is False
    assert ended.home_team == ""
    assert ended.away_team == ""
    assert ended.matchup_title == "未开始（开打后自动新建单局日志）"
    assert g.config.active_teams == []
    assert ended.log_path == snap1.log_path  # Still allows opening the finished log!
    assert team_updates[-1] == []

    # Game 2 starts automatically with brand-new teams (Pistons vs Magic)
    mgr.record_event(
        SubtitleEvent(
            utterance_id=201,
            original="Piston fans, welcome to the Palace!",
            translation="活塞球迷，欢迎来到奥本山宫殿！",
            provider=ProviderKind.XAUDIO2_DRY,
            channel=SubtitleChannel.PA_DJ,
        )
    )
    mgr.record_event(
        SubtitleEvent(
            utterance_id=202,
            original="In this game, we'll see the Orlando Magic taking on the Detroit Pistons.",
            translation="本场比赛由奥兰多魔术客场挑战底特律活塞。",
            provider=ProviderKind.XAUDIO2_DRY,
            channel=SubtitleChannel.COMMENTARY,
        )
    )
    snap2 = mgr.snapshot()
    assert snap2.active is True
    assert snap2.game_seq == 2
    assert snap2.teams_locked is True
    assert snap2.home_team == "DET"
    assert snap2.away_team == "ORL"
    assert snap2.log_path is not None and snap2.log_path != snap1.log_path
    assert "魔术_vs_活塞" in snap2.log_path.name

