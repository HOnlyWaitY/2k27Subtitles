"""Veyra-inspired transparent always-on-top click-through HUD for NBA 2K27.

Features:
- Default pure-Chinese clean broadcast pill (alpha=0.62 dark rounded card,
  warm NBA accent bar, crisp Microsoft YaHei UI text with drop shadow)
- Click-through by default (mouse clicks pass straight into NBA 2K27);
  unlockable via System Tray to drag & save exact screen position
- Portable model directory (defaults to `<app_dir>/models`, off C: drive)
  plus folder picker in Settings and before first-run model download
- Full startup error popup + persistent `<app_dir>/logs/nba2k_subtitles.log`
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import subprocess
import sys
import threading
import traceback

from ..assets import AssetManager
from ..audio.capture import list_audio_devices
from ..config import AppConfig, project_root
from ..pipeline import SubtitlePipeline
from ..providers.asr_provider import LiveAsrSubtitleProvider
from ..session import MatchSessionManager
from ..types import (
    DisplayMode,
    LatencyMetrics,
    ProviderKind,
    SubtitleChannel,
    SubtitleEvent,
)
from .console import create_match_console_window
from .web_overlay import WebOverlayServer


def _log_file_path() -> Path:
    log_dir = project_root() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir / "nba2k_subtitles.log"


def _append_log(level: str, message: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] [{level}] {message}"
    if sys.stdout is not None:
        try:
            print(line, flush=True)
        except Exception:
            pass
    try:
        with _log_file_path().open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except Exception:
        pass


def _apply_win32_click_through(hwnd: int, click_through: bool) -> None:
    """Toggle Win32 WS_EX_TRANSPARENT so clicks never block NBA 2K27."""
    if sys.platform != "win32" or not hwnd:
        return
    try:
        import ctypes

        GWL_EXSTYLE = -20
        WS_EX_LAYERED = 0x00080000
        WS_EX_TRANSPARENT = 0x00000020
        user32 = ctypes.windll.user32
        style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        if click_through:
            style |= WS_EX_LAYERED | WS_EX_TRANSPARENT
        else:
            style = (style | WS_EX_LAYERED) & ~WS_EX_TRANSPARENT
        user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style)
    except Exception:
        pass


def _acquire_single_instance_mutex():
    """Ensure only one HUD/Console instance owns the XAudio2 pipe and llama-server on Windows."""
    if sys.platform != "win32":
        return None, True
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
        kernel32.CreateMutexW.restype = wintypes.HANDLE
        handle = kernel32.CreateMutexW(None, False, "Local\\NBA2K27SubtitlesSingleInstance")
        ERROR_ALREADY_EXISTS = 183
        if ctypes.get_last_error() == ERROR_ALREADY_EXISTS:
            # Try to restore & foreground the existing Match Console window.
            try:
                user32 = ctypes.windll.user32
                hwnd = user32.FindWindowW(None, "NBA 2K27 比赛控制台 · 单局独立日志与对阵热词")
                if hwnd:
                    SW_SHOW = 5
                    SW_RESTORE = 9
                    user32.ShowWindow(hwnd, SW_SHOW)
                    user32.ShowWindow(hwnd, SW_RESTORE)
                    user32.SetForegroundWindow(hwnd)
                else:
                    user32.MessageBoxW(
                        None,
                        "NBA 2K27 实时解说字幕已在右下角托盘运行！\n请双击任务栏右下角金色「2K」图标打开比赛控制台，避免重复启动抢占干声管道。",
                        "NBA 2K27 实时解说中文字幕",
                        0x40,
                    )
            except Exception:
                pass
            if handle:
                kernel32.CloseHandle(handle)
            return None, False
        return handle, True
    except Exception:
        return None, True


def run_hud_app(config: AppConfig, config_path: Path) -> int:
    """Launch the PySide6 dual-lane floating HUD, system tray, and live subtitle pipeline."""
    _mutex_handle, is_primary = _acquire_single_instance_mutex()
    if not is_primary:
        return 0

    from ..cpu_guard import apply_background_cpu_policy

    apply_background_cpu_policy(config.asr.cpu_isolate_cores)
    from PySide6.QtCore import (
        QObject,
        QPoint,
        Qt,
        QTimer,
        Signal,
    )
    from PySide6.QtGui import QAction, QColor, QFont, QFontMetrics, QIcon, QPainter, QPixmap
    from PySide6.QtWidgets import (
        QApplication,
        QCheckBox,
        QComboBox,
        QDialog,
        QDialogButtonBox,
        QDoubleSpinBox,
        QFileDialog,
        QFormLayout,
        QFrame,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QMenu,
        QMessageBox,
        QProgressDialog,
        QPushButton,
        QSizePolicy,
        QSpinBox,
        QSystemTrayIcon,
        QVBoxLayout,
        QWidget,
    )

    class Bridge(QObject):
        subtitle_received = Signal(object)
        status_received = Signal(str)
        startup_failed = Signal(str)
        download_progress = Signal(str, int, int)
        download_finished = Signal(bool, str)
        session_changed = Signal(object)
        connection_changed = Signal(bool)

    def _make_tray_icon() -> QIcon:
        pm = QPixmap(64, 64)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        p.setBrush(QColor("#F59E0B"))
        p.setPen(Qt.NoPen)
        p.drawEllipse(4, 4, 56, 56)
        p.setPen(QColor("#111318"))
        font = QFont("Microsoft YaHei UI", 22, QFont.Bold)
        p.setFont(font)
        p.drawText(pm.rect(), Qt.AlignCenter, "2K")
        p.end()
        return QIcon(pm)

    class SubtitleHudWindow(QWidget):
        """Frameless single-line translucent subtitle bar (supports Commentary & PA/DJ lanes)."""

        def __init__(
            self,
            cfg: AppConfig,
            channel: SubtitleChannel = SubtitleChannel.COMMENTARY,
            per_game_logging_active=None,
        ) -> None:
            super().__init__(None)
            self.cfg = cfg
            self.channel = channel
            self._is_pa = channel == SubtitleChannel.PA_DJ
            self._per_game_logging_active = per_game_logging_active or (lambda: False)
            self._drag_origin: QPoint | None = None
            self._unlocked = not cfg.hud.click_through
            self._has_content = False

            title = "NBA 2K27 现场 DJ / PA 字幕" if self._is_pa else "NBA 2K27 实时解说字幕"
            self.setWindowTitle(title)
            self.setAttribute(Qt.WA_TranslucentBackground, True)
            self.setAttribute(Qt.WA_ShowWithoutActivating, True)
            self.setWindowOpacity(1.0)
            self._apply_window_flags()

            outer = QVBoxLayout(self)
            outer.setContentsMargins(10, 8, 10, 8)
            outer.setSizeConstraint(QVBoxLayout.SetFixedSize)

            self.card = QFrame(self)
            self.card.setObjectName("subtitleCard")
            card_layout = QHBoxLayout(self.card)
            card_layout.setContentsMargins(14, 8 if self._is_pa else 9, 16, 8 if self._is_pa else 9)
            card_layout.setSpacing(10 if self._is_pa else 12)

            self.accent_bar = QFrame(self.card)
            self.accent_bar.setFixedWidth(4)
            card_layout.addWidget(self.accent_bar)

            # Distinct pill badge for the Arena PA / DJ lane so it never blends with broadcast commentary.
            self.channel_tag = QLabel("现场DJ" if self._is_pa else "", self.card)
            self.channel_tag.setWordWrap(False)
            self.channel_tag.setAlignment(Qt.AlignCenter)
            self.channel_tag.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            if self._is_pa:
                card_layout.addWidget(self.channel_tag, 0, Qt.AlignVCenter)
            else:
                self.channel_tag.hide()

            text_col = QVBoxLayout()
            text_col.setContentsMargins(0, 0, 0, 0)
            text_col.setSpacing(3)

            # Strict single-line labels (setWordWrap(False)) prevent chaotic wrapping.
            # Avoid QGraphicsDropShadowEffect & opacity animations so DX12 MPO / DWM stay stutter-free.
            self.primary_label = QLabel("", self.card)
            self.primary_label.setWordWrap(False)
            self.primary_label.setTextFormat(Qt.PlainText)
            self.primary_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            self.primary_label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
            text_col.addWidget(self.primary_label)

            self.secondary_label = QLabel("", self.card)
            self.secondary_label.setWordWrap(False)
            self.secondary_label.setTextFormat(Qt.PlainText)
            self.secondary_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            self.secondary_label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
            self.secondary_label.hide()
            text_col.addWidget(self.secondary_label)

            card_layout.addLayout(text_col)

            self.meta_label = QLabel("", self.card)
            self.meta_label.setWordWrap(False)
            self.meta_label.setAlignment(Qt.AlignRight | Qt.AlignBottom)
            card_layout.addWidget(self.meta_label)

            outer.addWidget(self.card)

            self._hide_timer = QTimer(self)
            self._hide_timer.setSingleShot(True)
            self._hide_timer.timeout.connect(self._fade_out)

            self.apply_style()
            self.reposition_from_config()

        def _lane_accent_color(self) -> str:
            return self.cfg.hud.pa_accent_color if self._is_pa else self.cfg.hud.accent_color

        def _lane_font_size(self) -> int:
            return int(self.cfg.hud.pa_font_size if self._is_pa else self.cfg.hud.font_size)

        def _lane_anchor(self) -> tuple[float, float]:
            if self._is_pa:
                return float(self.cfg.hud.pa_anchor_x), float(self.cfg.hud.pa_anchor_y)
            return float(self.cfg.hud.anchor_x), float(self.cfg.hud.anchor_y)

        def _apply_window_flags(self) -> None:
            flags = Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool
            if not self._unlocked:
                flags |= Qt.WindowTransparentForInput
            self.setWindowFlags(flags)

        def set_unlocked(self, unlocked: bool) -> None:
            self._unlocked = unlocked
            if not self._is_pa:
                self.cfg.hud.click_through = not unlocked
            self._apply_window_flags()
            self.show()
            _apply_win32_click_through(int(self.winId()), not unlocked)
            if unlocked:
                if self._is_pa:
                    self.show_text("拖动此【现场DJ】字幕条到合适位置（默认顶部）", "", "拖动模式", 14.0)
                else:
                    self.show_text("拖动此【解说】字幕条到合适位置，再从托盘取消勾选「解锁拖动定位」", "", "拖动模式", 14.0)
            else:
                self.save_anchor_position()
                if self._is_pa:
                    self.show_text("现场 DJ 字幕位置已锁定", "", "已锁定", 2.0)
                else:
                    self.show_text("字幕位置已锁定（点击穿透已开启）", "", "已锁定", 2.2)

        def _max_text_width(self) -> int:
            screen = QApplication.primaryScreen()
            screen_cap = int(screen.availableGeometry().width() * 0.86) if screen else 1360
            reserve = 170 if self._is_pa else 96
            return max(440, min(int(self.cfg.hud.max_width), screen_cap) - reserve)

        def _apply_label_font_and_text(
            self,
            label: QLabel,
            text: str,
            color: str,
            base_px: int,
            bold: bool = False,
        ) -> None:
            single = " ".join(text.split())
            if not single:
                label.setText("")
                return
            max_px = self._max_text_width()
            min_px = max(14, base_px - 8)
            chosen_px = base_px
            font = QFont(self.cfg.hud.font_family)
            font.setWeight(QFont.Medium if bold else QFont.Normal)
            for px in range(base_px, min_px - 1, -2):
                font.setPixelSize(px)
                if QFontMetrics(font).horizontalAdvance(single) <= max_px:
                    chosen_px = px
                    break
                chosen_px = px
            font.setPixelSize(chosen_px)
            fm = QFontMetrics(font)
            fitted = fm.elidedText(single, Qt.ElideRight, max_px) if fm.horizontalAdvance(single) > max_px else single
            weight_css = "500" if bold else "400"
            label.setStyleSheet(
                f"color: {color};"
                f"font-family: '{self.cfg.hud.font_family}', 'Microsoft YaHei', sans-serif;"
                f"font-size: {chosen_px}px;"
                f"font-weight: {weight_css};"
                f"background: transparent;"
            )
            label.setText(fitted)

        def apply_style(self) -> None:
            hud = self.cfg.hud
            alpha = max(0.0, min(1.0, float(hud.background_opacity)))
            bg_a = int(round(alpha * 255))
            border_a = int(round(min(1.0, alpha + 0.12) * 55))
            accent = self._lane_accent_color()
            font_px = self._lane_font_size()
            if self._is_pa:
                self.card.setStyleSheet(
                    f"QFrame#subtitleCard {{"
                    f"  background-color: rgba(12, 22, 34, {bg_a});"
                    f"  border: 1px solid rgba(56, 189, 248, {max(55, border_a)});"
                    f"  border-radius: 11px;"
                    f"}}"
                )
                self.channel_tag.setStyleSheet(
                    "color: #BAE6FD;"
                    "background-color: rgba(56, 189, 248, 48);"
                    "border: 1px solid rgba(56, 189, 248, 120);"
                    "border-radius: 6px;"
                    "padding: 2px 7px;"
                    f"font-family: '{hud.font_family}', 'Microsoft YaHei', sans-serif;"
                    "font-size: 12px;"
                    "font-weight: 600;"
                )
            else:
                self.card.setStyleSheet(
                    f"QFrame#subtitleCard {{"
                    f"  background-color: rgba(15, 17, 23, {bg_a});"
                    f"  border: 1px solid rgba(255, 255, 255, {border_a});"
                    f"  border-radius: 12px;"
                    f"}}"
                )
            self.accent_bar.setStyleSheet(f"background-color: {accent}; border-radius: 2px;")
            self.meta_label.setStyleSheet(
                "color: rgba(212, 212, 216, 175);"
                "font-family: 'Consolas', 'Microsoft YaHei UI', monospace;"
                "font-size: 11px;"
                "background: transparent;"
            )
            if self.primary_label.text():
                self._apply_label_font_and_text(
                    self.primary_label, self.primary_label.text(), hud.text_color, font_px, bold=True
                )
            if self.secondary_label.text():
                sec_size = max(13, int(round(font_px * 0.65)))
                self._apply_label_font_and_text(
                    self.secondary_label, self.secondary_label.text(), hud.secondary_color, sec_size, bold=False
                )
            self.meta_label.setVisible(hud.show_latency_badge and bool(self.meta_label.text()))
            self.adjustSize()

        def reposition_from_config(self) -> None:
            screen = QApplication.primaryScreen()
            if screen is None:
                return
            geom = screen.availableGeometry()
            self.adjustSize()
            hint = self.sizeHint()
            w = max(hint.width(), 160)
            h = max(hint.height(), 44)
            ax, ay = self._lane_anchor()
            cx = geom.x() + int(geom.width() * ax)
            cy = geom.y() + int(geom.height() * ay)
            x = max(geom.x() + 16, min(geom.right() - w - 16, cx - w // 2))
            y = max(geom.y() + 16, min(geom.bottom() - h - 16, cy - h // 2))
            if (x, y) != (self.x(), self.y()):
                self.move(x, y)

        def save_anchor_position(self) -> None:
            screen = QApplication.primaryScreen()
            if screen is None:
                return
            geom = screen.availableGeometry()
            center = self.geometry().center()
            ax = round((center.x() - geom.x()) / max(1, geom.width()), 4)
            ay = round((center.y() - geom.y()) / max(1, geom.height()), 4)
            if self._is_pa:
                self.cfg.hud.pa_anchor_x = ax
                self.cfg.hud.pa_anchor_y = ay
            else:
                self.cfg.hud.anchor_x = ax
                self.cfg.hud.anchor_y = ay
            self.cfg.save(config_path)

        def show_event(self, event: SubtitleEvent) -> None:
            mode = self.cfg.hud.display_mode
            if event.is_draft and mode == DisplayMode.CHINESE_ONLY.value:
                return
            if not event.is_draft and not self._per_game_logging_active():
                m = event.metrics
                level = "PA" if self._is_pa else "SUB"
                src_tag = ""
                if event.provider == ProviderKind.FINGERPRINT:
                    src_tag = "[CACHE] "
                elif event.provider == ProviderKind.XAUDIO2_DRY:
                    src_tag = "[XAUDIO2] "
                elif m.cache_hit:
                    src_tag = "[CACHE] "
                _append_log(
                    level,
                    f"#{event.utterance_id} BUF={m.buf_ms:.0f}ms VAD={m.vad_wait_ms:.0f}ms ASR={m.asr_ms:.0f}ms "
                    f"LLM={m.translate_ms:.0f}ms 总计={m.total_ms:.0f}ms "
                    f"{src_tag}| 中: {event.translation} | 英: {event.original}",
                )
            if mode == DisplayMode.ENGLISH_ONLY.value:
                primary, secondary = event.original, ""
            elif mode == DisplayMode.BILINGUAL.value:
                primary = event.translation or event.original
                secondary = event.original if event.translation else ""
            else:
                primary, secondary = event.translation, ""
            if not primary.strip():
                return

            badge = ""
            if self.cfg.hud.show_latency_badge:
                if event.provider == ProviderKind.FINGERPRINT or event.metrics.cache_hit:
                    badge = "⚡秒出"
                elif event.provider == ProviderKind.XAUDIO2_DRY:
                    badge = f"干声 {event.metrics.total_ms / 1000.0:.1f}s" if event.metrics.total_ms > 0 else "干声"
                elif event.metrics.total_ms > 0:
                    badge = f"{event.metrics.total_ms / 1000.0:.1f}s"
            self.show_text(primary, secondary, badge, event.display_seconds)

        def show_text(self, primary: str, secondary: str, badge: str, duration_s: float) -> None:
            hud = self.cfg.hud
            font_px = self._lane_font_size()
            self._apply_label_font_and_text(
                self.primary_label, primary, hud.text_color, font_px, bold=True
            )
            if secondary and secondary.strip():
                sec_size = max(13, int(round(font_px * 0.65)))
                self._apply_label_font_and_text(
                    self.secondary_label, secondary, hud.secondary_color, sec_size, bold=False
                )
                self.secondary_label.show()
            else:
                self.secondary_label.setText("")
                self.secondary_label.hide()

            self.meta_label.setText(badge)
            self.meta_label.setVisible(bool(badge) and hud.show_latency_badge)
            self.card.adjustSize()
            self.adjustSize()
            self.reposition_from_config()

            if self.windowOpacity() != 1.0:
                self.setWindowOpacity(1.0)
            if not self.isVisible():
                self.show()
                _apply_win32_click_through(int(self.winId()), not self._unlocked)

            self._has_content = True
            self._hide_timer.start(int(max(1.5, duration_s) * 1000))

        def _fade_out(self) -> None:
            if self._unlocked:
                return
            self._has_content = False
            # Hide completely between cues so no invisible topmost layered window blocks DX12 MPO.
            self.hide()

        def mousePressEvent(self, event) -> None:  # noqa: N802
            if self._unlocked and event.button() == Qt.LeftButton:
                self._drag_origin = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
                event.accept()

        def mouseMoveEvent(self, event) -> None:  # noqa: N802
            if self._unlocked and self._drag_origin is not None:
                self.move(event.globalPosition().toPoint() - self._drag_origin)
                event.accept()

        def mouseReleaseEvent(self, event) -> None:  # noqa: N802
            if self._unlocked and self._drag_origin is not None:
                self._drag_origin = None
                self.save_anchor_position()
                event.accept()

    class SettingsDialog(QDialog):
        """Compact settings dialog for display mode, Phase 2 XAudio2 dry stem, PA/DJ HUD, and models."""

        def __init__(
            self,
            cfg: AppConfig,
            hud_win: SubtitleHudWindow,
            pa_hud_win: SubtitleHudWindow,
            pipeline: SubtitlePipeline,
        ) -> None:
            super().__init__()
            self.cfg = cfg
            self.hud_win = hud_win
            self.pa_hud_win = pa_hud_win
            self.pipeline = pipeline
            self.dir_changed = False
            self._orig_source_mode = cfg.audio.source_mode
            self._orig_dry_cache = cfg.audio.enable_dry_stem_cache
            self._orig_model_preset = cfg.translation.model_preset
            self._orig_runtime_backend = cfg.translation.runtime_backend
            self._orig_gpu_layers = int(cfg.translation.gpu_layers)
            self._orig_asr_provider = cfg.asr.provider
            self._orig_cpu_isolate = int(cfg.asr.cpu_isolate_cores)
            self._orig_asr_threads = int(cfg.asr.num_threads)
            self.setWindowTitle("NBA 2K27 实时字幕设置")
            self.setMinimumWidth(560)

            layout = QVBoxLayout(self)
            form = QFormLayout()

            self.mode_combo = QComboBox()
            self.mode_combo.addItem("纯中文（默认，推荐）", DisplayMode.CHINESE_ONLY.value)
            self.mode_combo.addItem("中英双语（上中下英）", DisplayMode.BILINGUAL.value)
            self.mode_combo.addItem("仅英文原文", DisplayMode.ENGLISH_ONLY.value)
            idx = self.mode_combo.findData(cfg.hud.display_mode)
            if idx >= 0:
                self.mode_combo.setCurrentIndex(idx)
            form.addRow("字幕模式:", self.mode_combo)

            self.font_spin = QSpinBox()
            self.font_spin.setRange(16, 56)
            self.font_spin.setValue(cfg.hud.font_size)
            form.addRow("解说字体大小 (px):", self.font_spin)

            self.pa_check = QCheckBox("显示现场 DJ / PA 独立字幕条（S5 声道，默认顶部青蓝条）")
            self.pa_check.setChecked(cfg.hud.show_pa_hud and cfg.audio.enable_pa_channel)
            form.addRow("现场 DJ 字幕:", self.pa_check)

            self.pa_font_spin = QSpinBox()
            self.pa_font_spin.setRange(14, 42)
            self.pa_font_spin.setValue(cfg.hud.pa_font_size)
            form.addRow("DJ 字体大小 (px):", self.pa_font_spin)

            self.opacity_spin = QDoubleSpinBox()
            self.opacity_spin.setRange(0.0, 0.95)
            self.opacity_spin.setSingleStep(0.05)
            self.opacity_spin.setValue(cfg.hud.background_opacity)
            form.addRow("底板透明度:", self.opacity_spin)

            self.latency_check = QCheckBox("角落显示来源与耗时角标 (如 干声 0.3s / ⚡秒出)")
            self.latency_check.setChecked(cfg.hud.show_latency_badge)
            form.addRow("", self.latency_check)

            self.source_mode_combo = QComboBox()
            self.source_mode_combo.addItem("自动（优先 XAudio2 纯净干声，未连接自动回落 WASAPI）", "auto")
            self.source_mode_combo.addItem("仅 XAudio2 纯净干声（需安装桥接 DLL）", "xaudio2")
            self.source_mode_combo.addItem("仅 WASAPI 系统回环（Phase 1 兼容模式）", "wasapi")
            sm_idx = self.source_mode_combo.findData(cfg.audio.source_mode)
            if sm_idx >= 0:
                self.source_mode_combo.setCurrentIndex(sm_idx)
            form.addRow("音频采集模式:", self.source_mode_combo)

            cache_n = 0
            if isinstance(pipeline.primary_provider, LiveAsrSubtitleProvider):
                cache_n = pipeline.primary_provider.dry_stem_cache_count()
            self.dry_cache_check = QCheckBox(
                f"启用本地干声 SQLite 缓存（当前已缓存 {cache_n} 条，重复语音 <1ms 秒出）"
            )
            self.dry_cache_check.setChecked(cfg.audio.enable_dry_stem_cache)
            form.addRow("干声秒出缓存:", self.dry_cache_check)

            dir_row = QHBoxLayout()
            self.data_dir_edit = QLineEdit(str(cfg.resolved_data_dir()))
            browse_btn = QPushButton("浏览...")
            browse_btn.clicked.connect(self._browse_dir)
            dir_row.addWidget(self.data_dir_edit, stretch=1)
            dir_row.addWidget(browse_btn)
            form.addRow("模型与缓存目录:", dir_row)

            from ..glossary import list_available_season_packs

            self.season_combo = QComboBox()
            self.season_combo.addItem("仅基础现代名单（不含经典赛季包）", "")
            for sid, label in list_available_season_packs():
                self.season_combo.addItem(label, sid)
            cur_season = cfg.glossary.season_packs[0] if cfg.glossary.season_packs else ""
            s_idx = self.season_combo.findData(cur_season)
            if s_idx >= 0:
                self.season_combo.setCurrentIndex(s_idx)
            form.addRow("NBA 赛季名单包:", self.season_combo)

            self.mc_en_edit = QLineEdit(cfg.glossary.mycareer_name_en)
            self.mc_zh_edit = QLineEdit(cfg.glossary.mycareer_name_zh)
            form.addRow("MyCareer 球员英文名:", self.mc_en_edit)
            form.addRow("MyCareer 球员中文译名:", self.mc_zh_edit)

            self.device_combo = QComboBox()
            self.device_combo.addItem("自动（默认扬声器回环）", "")
            for dev in list_audio_devices():
                suffix = " [默认]" if dev.is_default else ""
                self.device_combo.addItem(f"{dev.name} ({dev.channels}ch){suffix}", dev.device_id)
            dev_idx = self.device_combo.findData(cfg.audio.device)
            if dev_idx >= 0:
                self.device_combo.setCurrentIndex(dev_idx)
            form.addRow("WASAPI 回环设备:", self.device_combo)

            self.model_combo = QComboBox()
            self.model_combo.addItem("Qwen2.5-7B Q4（旗舰准确度，推荐 5070 Ti，约 4.4GB）", "qwen2.5-7b-q4")
            self.model_combo.addItem("Qwen2.5-3B Q4（均衡极速，默认，约 2.0GB）", "qwen2.5-3b-q4")
            self.model_combo.addItem("Qwen2.5-1.5B Q4（最省显存，约 1.1GB）", "qwen2.5-1.5b-q4")
            m_idx = self.model_combo.findData(cfg.translation.model_preset)
            if m_idx >= 0:
                self.model_combo.setCurrentIndex(m_idx)
            form.addRow("本地翻译模型:", self.model_combo)

            self.runtime_combo = QComboBox()
            self.runtime_combo.addItem("Vulkan GPU（默认，通用独显免依赖）", "vulkan")
            self.runtime_combo.addItem("NVIDIA CUDA 12 GPU（RTX 独立计算队列，减少与 DX12 抢显卡）", "cuda12")
            self.runtime_combo.addItem("仅 CPU（完全不占显卡，适合排查显卡卡顿）", "cpu")
            rt_idx = self.runtime_combo.findData(cfg.translation.runtime_backend)
            if rt_idx >= 0:
                self.runtime_combo.setCurrentIndex(rt_idx)
            form.addRow("翻译引擎后端:", self.runtime_combo)

            self.gpu_layers_spin = QSpinBox()
            self.gpu_layers_spin.setRange(0, 99)
            self.gpu_layers_spin.setValue(max(0, min(99, int(cfg.translation.gpu_layers))))
            self.gpu_layers_spin.setToolTip(
                "99 = 全部放显卡（默认最快）；若显存吃紧可调至 20~24 给游戏腾出 1.5GB 显存"
            )
            form.addRow("GPU 显存卸载层数 (0~99):", self.gpu_layers_spin)

            self.asr_provider_combo = QComboBox()
            self.asr_provider_combo.addItem("自动（已装 CUDA 包用显卡，否则用 CPU）", "auto")
            self.asr_provider_combo.addItem("NVIDIA RTX 显卡 (CUDA 加速，需先运行 Enable-GPU-ASR.bat)", "cuda")
            self.asr_provider_combo.addItem("仅 CPU（不占显卡，显卡高负载时推荐）", "cpu")
            ap_idx = self.asr_provider_combo.findData(cfg.asr.provider)
            if ap_idx >= 0:
                self.asr_provider_combo.setCurrentIndex(ap_idx)
            form.addRow("语音识别设备:", self.asr_provider_combo)

            self.cpu_isolate_spin = QSpinBox()
            self.cpu_isolate_spin.setRange(0, 8)
            self.cpu_isolate_spin.setValue(max(0, min(8, int(cfg.asr.cpu_isolate_cores))))
            self.cpu_isolate_spin.setToolTip(
                "默认 0 = 不限制（推荐，避免拖慢延迟）；仅在纯 CPU 推理且 CPU 持续 100% 满载时再设为 4~6"
            )
            form.addRow("CPU 物理核心隔离核数 (0=不限制):", self.cpu_isolate_spin)

            self.asr_threads_spin = QSpinBox()
            self.asr_threads_spin.setRange(1, 8)
            self.asr_threads_spin.setValue(max(1, min(8, int(cfg.asr.num_threads))))
            self.asr_threads_spin.setToolTip(
                "Parakeet 运行在 CPU 时的线程数（推荐 4）；CUDA 显卡模式会自动固定为 1 轻量线程"
            )
            form.addRow("语音识别 CPU 线程数 (推荐 4):", self.asr_threads_spin)

            layout.addLayout(form)

            test_btn = QPushButton("同时预览【解说字幕】与【现场 DJ 字幕】效果")
            test_btn.clicked.connect(self._send_preview)
            layout.addWidget(test_btn)

            buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
            buttons.accepted.connect(self._apply_and_accept)
            buttons.rejected.connect(self.reject)
            layout.addWidget(buttons)

        def _browse_dir(self) -> None:
            chosen = QFileDialog.getExistingDirectory(
                self,
                "选择离线模型存放目录（建议放在 D/E/F 盘）",
                self.data_dir_edit.text().strip() or str(project_root()),
            )
            if chosen:
                self.data_dir_edit.setText(chosen)

        def _send_preview(self) -> None:
            self.cfg.hud.display_mode = str(self.mode_combo.currentData())
            self.cfg.hud.font_size = int(self.font_spin.value())
            self.cfg.hud.pa_font_size = int(self.pa_font_spin.value())
            self.cfg.hud.background_opacity = float(self.opacity_spin.value())
            self.cfg.hud.show_latency_badge = self.latency_check.isChecked()
            self.hud_win.apply_style()
            self.pa_hud_win.apply_style()
            self.hud_win.show_event(
                SubtitleEvent(
                    utterance_id=0,
                    original="McGrady steps back from way downtown — BANG!",
                    translation="麦迪弧顶后撤步超远三分——一箭穿心！",
                    provider=ProviderKind.XAUDIO2_DRY,
                    channel=SubtitleChannel.COMMENTARY,
                    display_seconds=5.0,
                    metrics=LatencyMetrics(buf_ms=1800, vad_wait_ms=0, asr_ms=115, translate_ms=95, total_ms=210),
                )
            )
            if self.pa_check.isChecked():
                self.pa_hud_win.show_event(
                    SubtitleEvent(
                        utterance_id=0,
                        original="Three-pointer by Tracy McGrady!",
                        translation="三分命中——特雷西·麦迪！",
                        provider=ProviderKind.FINGERPRINT,
                        channel=SubtitleChannel.PA_DJ,
                        display_seconds=5.0,
                        metrics=LatencyMetrics(buf_ms=1500, total_ms=1, cache_hit=True),
                    )
                )

        def _apply_and_accept(self) -> None:
            new_dir = self.data_dir_edit.text().strip()
            if new_dir and Path(new_dir).expanduser().resolve() != self.cfg.resolved_data_dir():
                self.cfg.data_dir = str(Path(new_dir).expanduser().resolve())
                self.dir_changed = True
            self.cfg.hud.display_mode = str(self.mode_combo.currentData())
            self.cfg.hud.font_size = int(self.font_spin.value())
            self.cfg.hud.pa_font_size = int(self.pa_font_spin.value())
            self.cfg.hud.show_pa_hud = self.pa_check.isChecked()
            self.cfg.audio.enable_pa_channel = self.pa_check.isChecked()
            self.cfg.hud.background_opacity = float(self.opacity_spin.value())
            self.cfg.hud.show_latency_badge = self.latency_check.isChecked()
            self.cfg.audio.source_mode = str(self.source_mode_combo.currentData())
            self.cfg.audio.enable_dry_stem_cache = self.dry_cache_check.isChecked()
            self.cfg.audio.device = str(self.device_combo.currentData())
            self.cfg.translation.model_preset = str(self.model_combo.currentData())
            self.cfg.translation.runtime_backend = str(self.runtime_combo.currentData())
            self.cfg.translation.gpu_layers = int(self.gpu_layers_spin.value())
            self.cfg.asr.provider = str(self.asr_provider_combo.currentData())
            self.cfg.asr.cpu_isolate_cores = int(self.cpu_isolate_spin.value())
            self.cfg.asr.num_threads = int(self.asr_threads_spin.value())
            chosen_season = str(self.season_combo.currentData())
            self.cfg.glossary.season_packs = [chosen_season] if chosen_season else []
            self.pipeline.glossary.set_mycareer_name(self.mc_en_edit.text(), self.mc_zh_edit.text())
            self.cfg.save(config_path)
            self.hud_win.apply_style()
            self.pa_hud_win.apply_style()
            if not self.cfg.hud.show_pa_hud:
                self.pa_hud_win.hide()
            if self.dir_changed:
                QMessageBox.information(
                    self,
                    "模型目录已更改",
                    f"模型目录已保存到：\n{self.cfg.resolved_data_dir()}\n\n"
                    "重新启动程序（或点击托盘「检查并修复离线模型」）即可生效。",
                )
            elif (
                self.cfg.audio.source_mode != self._orig_source_mode
                or self.cfg.audio.enable_dry_stem_cache != self._orig_dry_cache
                or self.cfg.translation.model_preset != self._orig_model_preset
                or self.cfg.translation.runtime_backend != self._orig_runtime_backend
                or int(self.cfg.translation.gpu_layers) != self._orig_gpu_layers
                or self.cfg.asr.provider != self._orig_asr_provider
                or int(self.cfg.asr.cpu_isolate_cores) != self._orig_cpu_isolate
                or int(self.cfg.asr.num_threads) != self._orig_asr_threads
            ):
                QMessageBox.information(
                    self,
                    "引擎设置已保存",
                    "翻译后端 / 语音识别设备 / 模型 / 音频源设置已保存，重启字幕程序后生效。\n"
                    "若刚切换为 CUDA 12 或新模型，下次启动时会自动检测并下载对应运行库/模型。",
                )
            self.accept()

    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)

    bridge = Bridge()
    pipeline = SubtitlePipeline(config)
    session_mgr = MatchSessionManager(config, pipeline.glossary)
    is_game_log_active = lambda: session_mgr.snapshot().active  # noqa: E731
    hud = SubtitleHudWindow(config, channel=SubtitleChannel.COMMENTARY, per_game_logging_active=is_game_log_active)
    pa_hud = SubtitleHudWindow(config, channel=SubtitleChannel.PA_DJ, per_game_logging_active=is_game_log_active)
    web_overlay: WebOverlayServer | None = None
    last_error = [""]

    if config.hud.enable_web_overlay:
        web_overlay = WebOverlayServer(config.hud)
        try:
            web_overlay.start()
            pipeline.add_subtitle_sink(web_overlay.publish)
        except OSError:
            web_overlay = None

    # Record every finalized subtitle into its dedicated per-game log under `logs/games/`.
    pipeline.add_subtitle_sink(session_mgr.record_event)

    def _on_teams_changed(teams: list[str]) -> None:
        config.save(config_path)
        if teams and isinstance(pipeline.primary_provider, LiveAsrSubtitleProvider):
            pipeline.primary_provider.reload_hotwords_async(
                on_status=lambda m: bridge.status_received.emit(m)
            )

    session_mgr.set_callbacks(
        on_teams_changed=_on_teams_changed,
        on_session_changed=lambda snap: bridge.session_changed.emit(snap),
        on_status=lambda msg: bridge.status_received.emit(msg),
    )

    if isinstance(pipeline.primary_provider, LiveAsrSubtitleProvider):
        def _on_x2_conn(connected: bool) -> None:
            session_mgr.on_xaudio2_connection_change(connected)
            bridge.connection_changed.emit(connected)

        pipeline.primary_provider.add_connection_sink(_on_x2_conn)

    tray = QSystemTrayIcon(_make_tray_icon(), app)
    tray.setToolTip("NBA 2K27 实时解说与现场DJ中文字幕（双击打开比赛控制台）")

    menu = QMenu()
    status_action = QAction("状态：初始化中...", menu)
    status_action.setEnabled(False)
    menu.addAction(status_action)
    menu.addSeparator()

    console_holder: list = []

    def _show_console() -> None:
        if console_holder:
            win = console_holder[0]
            win.show()
            win.raise_()
            win.activateWindow()

    open_console_action = QAction("打开比赛控制台（赛前选队 / 单局日志）...", menu)
    open_console_action.triggered.connect(_show_console)
    menu.addAction(open_console_action)

    toggle_vis_action = QAction("隐藏 / 显示解说字幕条", menu)
    toggle_vis_action.triggered.connect(lambda: hud.setVisible(not hud.isVisible()))
    menu.addAction(toggle_vis_action)

    pa_vis_action = QAction("显示现场 DJ / PA 独立字幕（S5）", menu)
    pa_vis_action.setCheckable(True)
    pa_vis_action.setChecked(config.hud.show_pa_hud)

    def _toggle_pa_hud(checked: bool) -> None:
        config.hud.show_pa_hud = checked
        config.audio.enable_pa_channel = checked
        config.save(config_path)
        if not checked:
            pa_hud.hide()

    pa_vis_action.triggered.connect(_toggle_pa_hud)
    menu.addAction(pa_vis_action)

    drag_action = QAction("解锁拖动定位（解说条 + DJ 条）", menu)
    drag_action.setCheckable(True)

    def _toggle_drag(checked: bool) -> None:
        drag_action.blockSignals(True)
        drag_action.setChecked(checked)
        drag_action.blockSignals(False)
        if console_holder:
            btn = console_holder[0].drag_btn
            btn.blockSignals(True)
            btn.setChecked(checked)
            btn.setText("锁定字幕位置" if checked else "解锁拖动字幕")
            btn.blockSignals(False)
        hud.set_unlocked(checked)
        if checked:
            if config.hud.show_pa_hud:
                pa_hud.set_unlocked(True)
        elif pa_hud._unlocked:
            pa_hud.set_unlocked(False)

    drag_action.triggered.connect(_toggle_drag)
    menu.addAction(drag_action)

    bilingual_action = QAction("切换中英双语显示", menu)
    bilingual_action.setCheckable(True)
    bilingual_action.setChecked(config.hud.display_mode == DisplayMode.BILINGUAL.value)

    def _toggle_bilingual(checked: bool) -> None:
        config.hud.display_mode = DisplayMode.BILINGUAL.value if checked else DisplayMode.CHINESE_ONLY.value
        config.save(config_path)

    bilingual_action.triggered.connect(_toggle_bilingual)
    menu.addAction(bilingual_action)

    def _open_settings() -> None:
        dlg = SettingsDialog(config, hud, pa_hud, pipeline)
        if dlg.exec():
            pa_vis_action.setChecked(config.hud.show_pa_hud)
            bilingual_action.setChecked(config.hud.display_mode == DisplayMode.BILINGUAL.value)
            if console_holder:
                console_holder[0].populate_teams()

    settings_action = QAction("高级设置与预览...", menu)
    settings_action.triggered.connect(_open_settings)
    menu.addAction(settings_action)

    def _launch_bridge_script(script_name: str) -> None:
        script_path = project_root() / "tools" / "xaudio2_bridge" / script_name
        if not script_path.exists():
            QMessageBox.warning(
                None,
                "未找到桥接脚本",
                f"找不到脚本文件：\n{script_path}\n\n请确认已解压完整发布包。",
            )
            return
        if sys.platform == "win32":
            try:
                subprocess.Popen(
                    ["cmd", "/c", "start", "", str(script_path)],
                    cwd=str(script_path.parent),
                )
            except Exception as exc:
                QMessageBox.warning(None, "启动脚本失败", f"无法运行 {script_name}：{exc}")
        else:
            QMessageBox.information(None, "仅限 Windows", f"请在 Windows 下双击运行：\n{script_path}")

    bridge_menu = menu.addMenu("XAudio2 纯净干声桥接（离线专享）")
    install_bridge_action = QAction("一键安装 / 升级干声桥接 DLL...", bridge_menu)
    install_bridge_action.triggered.connect(lambda: _launch_bridge_script("Install-XAudio2-Bridge.bat"))
    bridge_menu.addAction(install_bridge_action)

    uninstall_bridge_action = QAction("一键卸载干声桥接（恢复官方原版）...", bridge_menu)
    uninstall_bridge_action.triggered.connect(lambda: _launch_bridge_script("Uninstall-XAudio2-Bridge.bat"))
    bridge_menu.addAction(uninstall_bridge_action)

    def _launch_gpu_asr_script() -> None:
        script_path = project_root() / "Enable-GPU-ASR.bat"
        if not script_path.exists():
            QMessageBox.warning(
                None,
                "未找到加速脚本",
                f"找不到脚本文件：\n{script_path}\n\n请确认已解压完整发布包。",
            )
            return
        if sys.platform == "win32":
            try:
                subprocess.Popen(
                    ["cmd", "/c", "start", "", str(script_path)],
                    cwd=str(project_root()),
                )
            except Exception as exc:
                QMessageBox.warning(None, "启动脚本失败", f"无法运行 Enable-GPU-ASR.bat：{exc}")
        else:
            QMessageBox.information(None, "仅限 Windows", f"请在 Windows 下双击运行：\n{script_path}")

    gpu_asr_action = QAction("开启 RTX 显卡 GPU 语音识别加速 (Enable-GPU-ASR.bat)...", menu)
    gpu_asr_action.triggered.connect(_launch_gpu_asr_script)
    menu.addAction(gpu_asr_action)

    def _show_error_details() -> None:
        msg = last_error[0] or "当前没有启动报错。"
        x2_state = "未启用"
        cache_n = 0
        if isinstance(pipeline.primary_provider, LiveAsrSubtitleProvider):
            x2_state = "已连接（纯净干声直连中）" if pipeline.primary_provider.xaudio2_connected else "等待连接（WASAPI 自动兜底）"
            cache_n = pipeline.primary_provider.dry_stem_cache_count()
        snap = session_mgr.snapshot()
        game_log = str(snap.log_path) if snap.log_path else str(session_mgr.games_dir)
        QMessageBox.information(
            None,
            "运行状态与日志详情",
            f"{msg}\n\n"
            f"XAudio2 干声桥接：{x2_state}\n"
            f"本地干声缓存条数：{cache_n}\n"
            f"模型与缓存目录：{config.resolved_data_dir()}\n"
            f"单局解说日志：{game_log}\n"
            f"全局运行日志：{_log_file_path()}",
        )

    err_action = QAction("查看运行状态 / 日志路径...", menu)
    err_action.triggered.connect(_show_error_details)
    menu.addAction(err_action)

    if web_overlay is not None:
        obs_action = QAction(f"OBS 浏览器源: {web_overlay.url}", menu)
        obs_action.setEnabled(False)
        menu.addAction(obs_action)

    menu.addSeparator()
    quit_action = QAction("退出", menu)

    def _shutdown() -> None:
        session_mgr.end_match(reason="程序退出")
        pipeline.stop()
        if web_overlay is not None:
            web_overlay.stop()
        if console_holder:
            console_holder[0].force_close()
        tray.hide()
        app.quit()

    quit_action.triggered.connect(_shutdown)
    menu.addAction(quit_action)

    def _on_toggle_xaudio2_only(xaudio2_only: bool) -> None:
        if isinstance(pipeline.primary_provider, LiveAsrSubtitleProvider):
            pipeline.primary_provider.set_wasapi_fallback_enabled(not xaudio2_only)
            console.set_connection_state(
                pipeline.primary_provider.xaudio2_connected,
                pipeline.primary_provider.dry_stem_cache_count(),
            )

    app_icon = _make_tray_icon()
    app.setWindowIcon(app_icon)
    console = create_match_console_window(
        config=config,
        config_path=config_path,
        session_mgr=session_mgr,
        on_open_settings=_open_settings,
        on_toggle_drag=_toggle_drag,
        on_request_quit=_shutdown,
        on_toggle_xaudio2_only=_on_toggle_xaudio2_only,
        window_icon=app_icon,
    )
    console_holder.append(console)

    def _dispatch_subtitle(event: SubtitleEvent) -> None:
        if event.channel == SubtitleChannel.PA_DJ:
            if config.hud.show_pa_hud:
                pa_hud.show_event(event)
        else:
            hud.show_event(event)
        console.append_event(event)

    bridge.subtitle_received.connect(_dispatch_subtitle)
    pipeline.add_subtitle_sink(lambda ev: bridge.subtitle_received.emit(ev))

    def _on_tray_activated(reason) -> None:
        if reason in (QSystemTrayIcon.DoubleClick, QSystemTrayIcon.Trigger):
            _show_console()

    tray.activated.connect(_on_tray_activated)
    tray.setContextMenu(menu)
    tray.show()

    def _on_status(msg: str) -> None:
        _append_log("INFO", msg)
        short = msg if len(msg) <= 46 else msg[:43] + "..."
        status_action.setText(f"状态：{short}")
        console.set_status_text(msg)
        console.append_system_log(msg)
        if isinstance(pipeline.primary_provider, LiveAsrSubtitleProvider):
            console.set_connection_state(
                pipeline.primary_provider.xaudio2_connected,
                pipeline.primary_provider.dry_stem_cache_count(),
            )

    def _on_conn_ui(connected: bool) -> None:
        cache_n = (
            pipeline.primary_provider.dry_stem_cache_count()
            if isinstance(pipeline.primary_provider, LiveAsrSubtitleProvider)
            else 0
        )
        console.set_connection_state(connected, cache_n)

    def _on_startup_failed(full_err: str) -> None:
        last_error[0] = full_err
        _append_log("ERROR", full_err)
        status_action.setText("状态：启动失败（点下方「查看报错详情」）")
        console.set_status_text(f"启动失败：{full_err}")
        QMessageBox.warning(
            None,
            "NBA 2K27 字幕启动失败",
            f"启动过程中出现错误：\n\n{full_err}\n\n"
            f"模型目录：{config.resolved_data_dir()}\n"
            f"完整日志已保存至：{_log_file_path()}\n\n"
            "若提示模型文件损坏，可重新运行 Download-Models.bat 自动校验并修复。",
        )

    bridge.status_received.connect(_on_status)
    bridge.startup_failed.connect(_on_startup_failed)
    bridge.session_changed.connect(console.update_session)
    bridge.connection_changed.connect(_on_conn_ui)
    pipeline.add_status_sink(lambda msg: bridge.status_received.emit(msg))

    if config.hud.open_console_on_start:
        console.show()

    def _start_pipeline_async() -> None:
        def _worker() -> None:
            try:
                pipeline.start()
            except Exception as exc:
                _append_log("TRACE", traceback.format_exc())
                bridge.startup_failed.emit(str(exc))

        threading.Thread(target=_worker, name="pipeline-starter", daemon=True).start()

    downloading = [False]

    def _prompt_and_download() -> None:
        if downloading[0]:
            QMessageBox.information(None, "下载进行中", "离线模型正在后台下载中，请等待当前下载完成。")
            return
        assets = AssetManager(config)
        missing = assets.missing_assets()
        if not missing:
            hud.show_text("正在启动 NBA 2K27 实时解说字幕...", "", "启动中", 3.5)
            _start_pipeline_async()
            return

        total_mb = sum(a.approx_mb for a in missing)
        lines = "\n".join(f"• {a.display_name}" for a in missing)
        box = QMessageBox()
        box.setWindowTitle("下载 / 修复离线语音与翻译模型")
        box.setIcon(QMessageBox.Question)
        box.setText(
            f"检测到以下离线模型缺失或未通过完整性校验（约 {total_mb} MB，国内镜像加速）：\n\n"
            f"{lines}\n\n"
            f"模型保存位置（默认不占 C 盘）：\n{config.resolved_data_dir()}"
        )
        btn_dl = box.addButton("立即下载到当前目录", QMessageBox.AcceptRole)
        btn_dir = box.addButton("更换存放目录...", QMessageBox.ActionRole)
        box.addButton("稍后", QMessageBox.RejectRole)
        box.exec()

        clicked = box.clickedButton()
        if clicked == btn_dir:
            chosen = QFileDialog.getExistingDirectory(
                None,
                "选择模型存放目录（建议 D/E/F 盘）",
                str(config.resolved_data_dir().parent),
            )
            if chosen:
                config.data_dir = str(Path(chosen).expanduser().resolve())
                config.save(config_path)
            _prompt_and_download()
            return

        if clicked != btn_dl:
            hud.show_text("请先运行「Download-Models.bat」下载离线模型", "", "未就绪", 6.0)
            return

        downloading[0] = True
        progress = QProgressDialog("正在准备下载离线模型...", "取消", 0, 100)
        progress.setWindowTitle("NBA 2K27 字幕模型下载")
        progress.setWindowModality(Qt.ApplicationModal)
        progress.setMinimumWidth(480)
        progress.show()

        def _on_prog(label: str, received: int, total: int) -> None:
            if total > 0:
                pct = int(min(100, received * 100 // total))
                mb_r = received / (1024 * 1024)
                mb_t = total / (1024 * 1024)
                progress.setLabelText(f"正在下载：{label}\n{mb_r:.1f} MB / {mb_t:.1f} MB ({pct}%)")
                progress.setValue(pct)
            else:
                mb_r = received / (1024 * 1024)
                progress.setLabelText(f"正在下载：{label}\n已下载 {mb_r:.1f} MB...")

        def _on_done(ok: bool, err: str) -> None:
            downloading[0] = False
            progress.close()
            if ok:
                hud.show_text("离线模型校验通过，正在启动本地翻译引擎...", "", "启动中", 4.0)
                _start_pipeline_async()
            else:
                _on_startup_failed(f"模型下载失败：{err}")

        try:
            bridge.download_progress.disconnect()
            bridge.download_finished.disconnect()
        except Exception:
            pass
        bridge.download_progress.connect(_on_prog)
        bridge.download_finished.connect(_on_done)

        def _dl_worker() -> None:
            try:
                AssetManager(config).ensure_all(
                    progress_cb=lambda lbl, r, t: bridge.download_progress.emit(lbl, r, t),
                    status_cb=lambda m: bridge.status_received.emit(m),
                )
                bridge.download_finished.emit(True, "")
            except Exception as exc:
                _append_log("TRACE", traceback.format_exc())
                bridge.download_finished.emit(False, str(exc))

        threading.Thread(target=_dl_worker, name="asset-downloader", daemon=True).start()

    repair_action = QAction("检查 / 修复离线模型...", menu)
    repair_action.triggered.connect(_prompt_and_download)
    menu.insertAction(err_action, repair_action)

    _prompt_and_download()
    return app.exec()
