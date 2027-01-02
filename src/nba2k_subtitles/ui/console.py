"""NBA 2K27 Match Control Console (独立比赛控制台窗口).

Separate from the Settings dialog: lets the player select Home/Away teams before
tip-off (or rely on full zero-click auto-detection), automatically manages one
dedicated log file per game under `logs/games/`, focuses Parakeet BPE hotwords
on the two playing teams, and shows a live scrolling commentary + PA/DJ feed.
"""

from __future__ import annotations

from datetime import datetime
import html
import os
from pathlib import Path
import subprocess
import sys
from typing import Callable

from ..config import AppConfig
from ..session import MatchSessionManager, MatchSessionSnapshot
from ..types import ProviderKind, SubtitleChannel, SubtitleEvent


def _open_path_in_os(path: Path) -> None:
    try:
        if sys.platform == "win32":
            os.startfile(str(path))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
    except Exception:
        pass


def create_match_console_window(
    config: AppConfig,
    config_path: Path,
    session_mgr: MatchSessionManager,
    on_open_settings: Callable[[], None],
    on_toggle_drag: Callable[[bool], None],
    on_request_quit: Callable[[], None],
    on_toggle_xaudio2_only: Callable[[bool], None] | None = None,
    window_icon=None,
):
    """Instantiate and return the PySide6 `MatchConsoleWindow` widget."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QTextCursor
    from PySide6.QtWidgets import (
        QCheckBox,
        QComboBox,
        QFrame,
        QHBoxLayout,
        QLabel,
        QPushButton,
        QTextEdit,
        QVBoxLayout,
        QWidget,
    )

    class MatchConsoleWindow(QWidget):
        """Dedicated dark broadcast control deck for per-game team setup & live match logs."""

        def __init__(self) -> None:
            super().__init__(None)
            self._filter_mode = "all"  # "all" | "sub" | "pa" | "sys"
            self._force_close = False
            self._current_log_path: Path | None = None

            self.setWindowTitle("NBA 2K27 比赛控制台 · 单局独立日志与对阵热词")
            if window_icon is not None:
                self.setWindowIcon(window_icon)
            self.resize(860, 640)
            self.setMinimumSize(740, 520)
            self.setStyleSheet(
                """
                QWidget {
                    background-color: #0F1117;
                    color: #F4F4F5;
                    font-family: 'Microsoft YaHei UI', 'PingFang SC', sans-serif;
                    font-size: 13px;
                }
                QFrame#card {
                    background-color: #161B26;
                    border: 1px solid #262E3F;
                    border-radius: 10px;
                }
                QLabel#title {
                    font-size: 17px;
                    font-weight: 700;
                    color: #FAFAFA;
                }
                QLabel#sectionTitle {
                    font-size: 13px;
                    font-weight: 600;
                    color: #94A3B8;
                }
                QLabel#matchup {
                    font-size: 16px;
                    font-weight: 700;
                    color: #FBBF24;
                }
                QLabel#statVal {
                    font-size: 13px;
                    font-weight: 600;
                    color: #E2E8F0;
                }
                QLabel#logPath {
                    color: #94A3B8;
                    font-family: 'Consolas', 'Microsoft YaHei UI', monospace;
                    font-size: 12px;
                }
                QComboBox {
                    background-color: #0F141E;
                    border: 1px solid #334155;
                    border-radius: 6px;
                    padding: 5px 10px;
                    color: #F8FAFC;
                    min-width: 175px;
                }
                QComboBox:hover { border-color: #F59E0B; }
                QComboBox QAbstractItemView {
                    background-color: #161B26;
                    color: #F8FAFC;
                    selection-background-color: #F59E0B;
                    selection-color: #111318;
                }
                QPushButton {
                    background-color: #242C3D;
                    border: 1px solid #334155;
                    border-radius: 6px;
                    padding: 6px 13px;
                    color: #F1F5F9;
                    font-weight: 500;
                }
                QPushButton:hover {
                    background-color: #2E394E;
                    border-color: #475569;
                }
                QPushButton#primaryBtn {
                    background-color: #F59E0B;
                    border: 1px solid #F59E0B;
                    color: #111318;
                    font-weight: 700;
                }
                QPushButton#primaryBtn:hover {
                    background-color: #FBBF24;
                }
                QPushButton#dangerBtn {
                    background-color: #2B1D24;
                    border: 1px solid #7F1D1D;
                    color: #FCA5A5;
                }
                QPushButton#dangerBtn:hover {
                    background-color: #3F1D24;
                }
                QCheckBox {
                    spacing: 6px;
                    color: #CBD5E1;
                }
                QTextEdit#feed {
                    background-color: #0B0E14;
                    border: 1px solid #232B3A;
                    border-radius: 8px;
                    padding: 8px;
                    font-size: 13px;
                }
                """
            )

            root = QVBoxLayout(self)
            root.setContentsMargins(16, 14, 16, 14)
            root.setSpacing(12)

            # ---- Header Row ----
            header = QHBoxLayout()
            title_lbl = QLabel("NBA 2K27 比赛控制台")
            title_lbl.setObjectName("title")
            header.addWidget(title_lbl)

            self.conn_badge = QLabel("● 正在初始化本地引擎...")
            self.conn_badge.setStyleSheet(
                "color: #FCD34D; background-color: rgba(245, 158, 11, 0.14);"
                "border: 1px solid rgba(245, 158, 11, 0.4); border-radius: 10px;"
                "padding: 3px 10px; font-size: 12px; font-weight: 600;"
            )
            header.addWidget(self.conn_badge)
            header.addStretch(1)

            self.drag_btn = QPushButton("解锁拖动字幕")
            self.drag_btn.setCheckable(True)
            self.drag_btn.toggled.connect(on_toggle_drag)
            header.addWidget(self.drag_btn)

            settings_btn = QPushButton("高级设置...")
            settings_btn.clicked.connect(on_open_settings)
            header.addWidget(settings_btn)

            quit_btn = QPushButton("退出程序")
            quit_btn.setObjectName("dangerBtn")
            quit_btn.clicked.connect(on_request_quit)
            header.addWidget(quit_btn)
            root.addLayout(header)

            # ---- Card 1: Pre-Game Team Matchup & Automation ----
            setup_card = QFrame()
            setup_card.setObjectName("card")
            setup_lay = QVBoxLayout(setup_card)
            setup_lay.setContentsMargins(14, 12, 14, 12)
            setup_lay.setSpacing(10)

            sec1 = QLabel("赛前对阵设置（选好球队后可自动聚焦两队球星热词，并为每局生成独立日志文件）")
            sec1.setObjectName("sectionTitle")
            setup_lay.addWidget(sec1)

            team_row = QHBoxLayout()
            team_row.setSpacing(8)
            team_row.addWidget(QLabel("客队 (Away):"))
            self.away_combo = QComboBox()
            team_row.addWidget(self.away_combo)

            swap_btn = QPushButton("⇄")
            swap_btn.setFixedWidth(36)
            swap_btn.setToolTip("互换主客队")
            swap_btn.clicked.connect(self._swap_teams)
            team_row.addWidget(swap_btn)

            team_row.addWidget(QLabel("主队 (Home):"))
            self.home_combo = QComboBox()
            team_row.addWidget(self.home_combo)

            self.start_btn = QPushButton("开始新比赛（新建日志）")
            self.start_btn.setObjectName("primaryBtn")
            self.start_btn.clicked.connect(self._on_start_match)
            team_row.addWidget(self.start_btn)

            self.end_btn = QPushButton("结束本局")
            self.end_btn.clicked.connect(self._on_end_match)
            team_row.addWidget(self.end_btn)
            team_row.addStretch(1)
            setup_lay.addLayout(team_row)

            auto_row = QHBoxLayout()
            self.auto_check = QCheckBox("全自动分局与识别对阵（开打自动新建日志并聚焦热词）")
            self.auto_check.setChecked(config.hud.auto_match_session)
            self.auto_check.toggled.connect(self._on_toggle_auto)
            auto_row.addWidget(self.auto_check)
            auto_row.addSpacing(12)

            self.xaudio2_only_check = QCheckBox("仅收 2K27 纯净干声（禁录其他音乐/视频声音）")
            self.xaudio2_only_check.setChecked((config.audio.source_mode or "auto").lower() == "xaudio2")
            self.xaudio2_only_check.setToolTip(
                "勾选后彻底关闭系统扬声器回环（WASAPI），只接收游戏内 XAudio2 纯净干声，绝不会误翻译浏览器/播放器声音"
            )
            self.xaudio2_only_check.toggled.connect(self._on_toggle_xaudio2_only)
            auto_row.addWidget(self.xaudio2_only_check)
            auto_row.addStretch(1)

            self.open_on_start_check = QCheckBox("启动时显示控制台")
            self.open_on_start_check.setChecked(config.hud.open_console_on_start)
            self.open_on_start_check.toggled.connect(self._on_toggle_open_on_start)
            auto_row.addWidget(self.open_on_start_check)
            setup_lay.addLayout(auto_row)

            root.addWidget(setup_card)

            # ---- Card 2: Active Match Status & Dedicated Log File ----
            status_card = QFrame()
            status_card.setObjectName("card")
            status_lay = QVBoxLayout(status_card)
            status_lay.setContentsMargins(14, 10, 14, 10)
            status_lay.setSpacing(6)

            top_stat = QHBoxLayout()
            self.matchup_lbl = QLabel("未开始（开打后自动新建单局日志）")
            self.matchup_lbl.setObjectName("matchup")
            top_stat.addWidget(self.matchup_lbl)
            top_stat.addStretch(1)

            self.stats_lbl = QLabel("解说 0 条  |  现场DJ 0 条  |  ⚡缓存命中 0%  |  中位延迟 -- ms")
            self.stats_lbl.setObjectName("statVal")
            top_stat.addWidget(self.stats_lbl)
            status_lay.addLayout(top_stat)

            log_row = QHBoxLayout()
            self.log_path_lbl = QLabel(f"单局日志目录：{session_mgr.games_dir}")
            self.log_path_lbl.setObjectName("logPath")
            self.log_path_lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
            log_row.addWidget(self.log_path_lbl, stretch=1)

            self.open_log_btn = QPushButton("打开本局日志")
            self.open_log_btn.setEnabled(False)
            self.open_log_btn.clicked.connect(self._open_current_log)
            log_row.addWidget(self.open_log_btn)

            open_dir_btn = QPushButton("打开单局日志目录")
            open_dir_btn.clicked.connect(lambda: _open_path_in_os(session_mgr.games_dir))
            log_row.addWidget(open_dir_btn)
            status_lay.addLayout(log_row)

            self.status_line = QLabel("正在启动本地引擎，请稍候...")
            self.status_line.setStyleSheet("color: #94A3B8; font-size: 12px;")
            status_lay.addWidget(self.status_line)

            root.addWidget(status_card)

            # ---- Card 3: Live Commentary & PA/DJ Transcript Feed ----
            feed_card = QFrame()
            feed_card.setObjectName("card")
            feed_lay = QVBoxLayout(feed_card)
            feed_lay.setContentsMargins(14, 10, 14, 12)
            feed_lay.setSpacing(8)

            feed_bar = QHBoxLayout()
            feed_title = QLabel("本局实时解说词与运行状态（关闭此窗口仅隐藏到右下角托盘，不影响悬浮字幕）")
            feed_title.setObjectName("sectionTitle")
            feed_bar.addWidget(feed_title)
            feed_bar.addStretch(1)

            self.filter_combo = QComboBox()
            self.filter_combo.setMinimumWidth(120)
            self.filter_combo.addItem("全部消息", "all")
            self.filter_combo.addItem("仅转播解说 (S8)", "sub")
            self.filter_combo.addItem("仅现场 DJ (S5)", "pa")
            self.filter_combo.addItem("仅系统状态", "sys")
            self.filter_combo.currentIndexChanged.connect(self._on_filter_changed)
            feed_bar.addWidget(self.filter_combo)

            clear_btn = QPushButton("清空显示")
            clear_btn.clicked.connect(lambda: self.feed.clear())
            feed_bar.addWidget(clear_btn)
            feed_lay.addLayout(feed_bar)

            self.feed = QTextEdit()
            self.feed.setObjectName("feed")
            self.feed.setReadOnly(True)
            self.feed.document().setMaximumBlockCount(250)
            feed_lay.addWidget(self.feed, stretch=1)

            root.addWidget(feed_card, stretch=1)

            self._seen_game_seq = 0
            self.populate_teams()
            self.update_session(session_mgr.snapshot())

        def populate_teams(self) -> None:
            prev_home = str(self.home_combo.currentData() or "")
            prev_away = str(self.away_combo.currentData() or "")
            self.home_combo.clear()
            self.away_combo.clear()
            self.home_combo.addItem("自动识别主队", "")
            self.away_combo.addItem("自动识别客队", "")
            for abbr, zh in session_mgr.glossary.list_teams():
                label = f"{zh} ({abbr})"
                self.home_combo.addItem(label, abbr)
                self.away_combo.addItem(label, abbr)
            if prev_home:
                idx = self.home_combo.findData(prev_home)
                if idx >= 0:
                    self.home_combo.setCurrentIndex(idx)
            if prev_away:
                idx = self.away_combo.findData(prev_away)
                if idx >= 0:
                    self.away_combo.setCurrentIndex(idx)

        def _swap_teams(self) -> None:
            h_idx = self.home_combo.currentIndex()
            a_idx = self.away_combo.currentIndex()
            self.home_combo.setCurrentIndex(a_idx)
            self.away_combo.setCurrentIndex(h_idx)

        def _on_start_match(self) -> None:
            home = str(self.home_combo.currentData() or "")
            away = str(self.away_combo.currentData() or "")
            self.feed.clear()
            snap = session_mgr.start_match(home_team=home, away_team=away, source="manual")
            self.update_session(snap)

        def _on_end_match(self) -> None:
            snap = session_mgr.end_match(reason="控制台手动结束")
            self.update_session(snap)

        def _on_toggle_auto(self, checked: bool) -> None:
            config.hud.auto_match_session = checked
            config.save(config_path)

        def _on_toggle_open_on_start(self, checked: bool) -> None:
            config.hud.open_console_on_start = checked
            config.save(config_path)

        def _on_toggle_xaudio2_only(self, checked: bool) -> None:
            config.audio.source_mode = "xaudio2" if checked else "auto"
            config.save(config_path)
            if on_toggle_xaudio2_only is not None:
                on_toggle_xaudio2_only(checked)

        def _on_filter_changed(self) -> None:
            self._filter_mode = str(self.filter_combo.currentData() or "all")

        def _open_current_log(self) -> None:
            if self._current_log_path and self._current_log_path.exists():
                _open_path_in_os(self._current_log_path)

        def set_connection_state(self, connected: bool, cache_count: int = 0) -> None:
            if connected:
                self.conn_badge.setText(f"● XAudio2 纯净干声已直连 (S8+S5 · 缓存 {cache_count} 条)")
                self.conn_badge.setStyleSheet(
                    "color: #4ADE80; background-color: rgba(34, 197, 94, 0.14);"
                    "border: 1px solid rgba(34, 197, 94, 0.45); border-radius: 10px;"
                    "padding: 3px 10px; font-size: 12px; font-weight: 600;"
                )
            elif (config.audio.source_mode or "auto").lower() == "xaudio2":
                self.conn_badge.setText(f"● 等待 2K27 干声连接（已禁录其他软件 · 缓存 {cache_count} 条）")
                self.conn_badge.setStyleSheet(
                    "color: #38BDF8; background-color: rgba(56, 189, 248, 0.14);"
                    "border: 1px solid rgba(56, 189, 248, 0.45); border-radius: 10px;"
                    "padding: 3px 10px; font-size: 12px; font-weight: 600;"
                )
            else:
                self.conn_badge.setText(f"● 未连干声 · 当前为系统扬声器回环（会收其他软件 · 缓存 {cache_count} 条）")
                self.conn_badge.setStyleSheet(
                    "color: #FCD34D; background-color: rgba(245, 158, 11, 0.14);"
                    "border: 1px solid rgba(245, 158, 11, 0.4); border-radius: 10px;"
                    "padding: 3px 10px; font-size: 12px; font-weight: 600;"
                )

        def set_status_text(self, text: str) -> None:
            self.status_line.setText(text)

        def append_system_log(self, text: str) -> None:
            if self._filter_mode in ("sub", "pa"):
                return
            ts = datetime.now().strftime("%H:%M:%S")
            msg_html = html.escape(text)
            self.feed.append(
                f"<span style='color:#64748B;font-family:Consolas,monospace;font-size:11px;'>[{ts}]</span> "
                f"<span style='color:#34D399;font-weight:600;'>[系统]</span> "
                f"<span style='color:#CBD5E1;font-size:12px;'>{msg_html}</span>"
            )
            if self.isVisible() and not self.isMinimized():
                self.feed.moveCursor(QTextCursor.End)

        def update_session(self, snap: MatchSessionSnapshot) -> None:
            if snap.active and snap.game_seq > 0 and snap.game_seq != self._seen_game_seq:
                self._seen_game_seq = snap.game_seq
                self.feed.clear()
                self.append_system_log(
                    f"已开启第 {snap.game_seq} 局单局记录（{snap.matchup_title}）"
                )

            tag = ""
            if snap.active:
                tag = " [手动]" if snap.source == "manual" else (" [自动已锁定]" if snap.teams_locked else " [自动识别中]")
            self.matchup_lbl.setText(f"{snap.matchup_title}{tag}")

            total = snap.sub_count + snap.pa_count
            hit_pct = (snap.cache_hits * 100.0 / total) if total else 0.0
            med_txt = f"{snap.median_total_ms:.0f} ms" if snap.median_total_ms > 0 else "-- ms"
            self.stats_lbl.setText(
                f"解说 {snap.sub_count} 条  |  现场DJ {snap.pa_count} 条  |  "
                f"⚡缓存命中 {hit_pct:.1f}%  |  中位延迟 {med_txt}"
            )

            self._current_log_path = snap.log_path
            if snap.log_path is not None:
                prefix = "当前单局日志：" if snap.active else "上一局已保存日志："
                self.log_path_lbl.setText(f"{prefix}{snap.log_path}")
                self.open_log_btn.setEnabled(True)
            else:
                self.log_path_lbl.setText(f"单局日志目录：{session_mgr.games_dir}")
                self.open_log_btn.setEnabled(False)

            if not snap.active:
                # Reset team selectors back to auto-detect so Game 2 starts fresh cleanly.
                if self.home_combo.currentIndex() != 0:
                    self.home_combo.blockSignals(True)
                    self.home_combo.setCurrentIndex(0)
                    self.home_combo.blockSignals(False)
                if self.away_combo.currentIndex() != 0:
                    self.away_combo.blockSignals(True)
                    self.away_combo.setCurrentIndex(0)
                    self.away_combo.blockSignals(False)
            elif snap.teams_locked:
                if snap.home_team:
                    h_idx = self.home_combo.findData(snap.home_team)
                    if h_idx >= 0 and self.home_combo.currentIndex() != h_idx:
                        self.home_combo.setCurrentIndex(h_idx)
                if snap.away_team:
                    a_idx = self.away_combo.findData(snap.away_team)
                    if a_idx >= 0 and self.away_combo.currentIndex() != a_idx:
                        self.away_combo.setCurrentIndex(a_idx)

        def append_event(self, event: SubtitleEvent) -> None:
            if event.is_draft:
                return
            is_pa = event.channel == SubtitleChannel.PA_DJ
            if self._filter_mode == "sys":
                return
            if self._filter_mode == "sub" and is_pa:
                return
            if self._filter_mode == "pa" and not is_pa:
                return

            ts = datetime.now().strftime("%H:%M:%S")
            ch_color = "#38BDF8" if is_pa else "#F59E0B"
            ch_label = "现场DJ" if is_pa else "解说"
            if event.provider == ProviderKind.FINGERPRINT or event.metrics.cache_hit:
                badge = "⚡秒出"
                badge_color = "#4ADE80"
            else:
                badge = f"{event.metrics.total_ms:.0f}ms"
                badge_color = "#94A3B8"

            zh_html = html.escape(event.translation or "")
            en_html = html.escape(event.original or "")
            # Use QTextEdit.append() so each cue starts on its own clean paragraph block!
            self.feed.append(
                f"<span style='color:#64748B;font-family:Consolas,monospace;font-size:11px;'>[{ts}]</span> "
                f"<span style='color:{ch_color};font-weight:700;'>[{ch_label}]</span> "
                f"<span style='color:#FAFAFA;font-weight:600;font-size:14px;'>{zh_html}</span> "
                f"<span style='color:{badge_color};font-size:11px;font-family:Consolas,monospace;'>({badge})</span><br/>"
                f"<span style='color:#71717A;font-size:12px;'>&nbsp;&nbsp;&nbsp;&nbsp;{en_html}</span>"
            )
            if self.isVisible() and not self.isMinimized():
                self.feed.moveCursor(QTextCursor.End)

        def force_close(self) -> None:
            self._force_close = True
            self.close()

        def closeEvent(self, event) -> None:  # noqa: N802
            if self._force_close:
                event.accept()
                return
            event.ignore()
            self.hide()

    return MatchConsoleWindow()
