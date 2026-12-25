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
import sys
import threading
import traceback

from ..assets import AssetManager
from ..audio.capture import list_audio_devices
from ..config import AppConfig, project_root
from ..pipeline import SubtitlePipeline
from ..types import DisplayMode, LatencyMetrics, ProviderKind, SubtitleEvent
from .web_overlay import WebOverlayServer


def _log_file_path() -> Path:
    log_dir = project_root() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir / "nba2k_subtitles.log"


def _append_log(level: str, message: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] [{level}] {message}"
    print(line, flush=True)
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


def run_hud_app(config: AppConfig, config_path: Path) -> int:
    """Launch the PySide6 floating HUD, system tray, and live subtitle pipeline."""
    from PySide6.QtCore import (
        QEasingCurve,
        QObject,
        QPoint,
        QPropertyAnimation,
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
        QGraphicsDropShadowEffect,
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
        """Frameless single-line translucent subtitle bar styled after Veyra GameSub."""

        def __init__(self, cfg: AppConfig) -> None:
            super().__init__(None)
            self.cfg = cfg
            self._drag_origin: QPoint | None = None
            self._unlocked = not cfg.hud.click_through
            self._has_content = False

            self.setWindowTitle("NBA 2K27 实时解说字幕")
            self.setAttribute(Qt.WA_TranslucentBackground, True)
            self.setAttribute(Qt.WA_ShowWithoutActivating, True)
            self.setWindowOpacity(0.0)
            self._apply_window_flags()

            outer = QVBoxLayout(self)
            outer.setContentsMargins(10, 8, 10, 8)
            outer.setSizeConstraint(QVBoxLayout.SetFixedSize)

            self.card = QFrame(self)
            self.card.setObjectName("subtitleCard")
            card_layout = QHBoxLayout(self.card)
            card_layout.setContentsMargins(14, 9, 16, 9)
            card_layout.setSpacing(12)

            self.accent_bar = QFrame(self.card)
            self.accent_bar.setFixedWidth(4)
            card_layout.addWidget(self.accent_bar)

            text_col = QVBoxLayout()
            text_col.setContentsMargins(0, 0, 0, 0)
            text_col.setSpacing(3)

            # Strict single-line labels (setWordWrap(False)) prevent chaotic wrapping.
            self.primary_label = QLabel("", self.card)
            self.primary_label.setWordWrap(False)
            self.primary_label.setTextFormat(Qt.PlainText)
            self.primary_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            self.primary_label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
            shadow = QGraphicsDropShadowEffect(self.primary_label)
            shadow.setBlurRadius(5)
            shadow.setOffset(0, 1)
            shadow.setColor(QColor(0, 0, 0, 220))
            self.primary_label.setGraphicsEffect(shadow)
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

            # Animate top-level windowOpacity instead of a nested QGraphicsOpacityEffect
            # to avoid Qt6 QPainter conflicts with primary_label's drop shadow.
            self._fade_anim = QPropertyAnimation(self, b"windowOpacity", self)
            self._fade_anim.setEasingCurve(QEasingCurve.OutCubic)

            self._hide_timer = QTimer(self)
            self._hide_timer.setSingleShot(True)
            self._hide_timer.timeout.connect(self._fade_out)

            self.apply_style()
            self.reposition_from_config()

        def _apply_window_flags(self) -> None:
            flags = Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool
            if not self._unlocked:
                flags |= Qt.WindowTransparentForInput
            self.setWindowFlags(flags)

        def set_unlocked(self, unlocked: bool) -> None:
            self._unlocked = unlocked
            self.cfg.hud.click_through = not unlocked
            self._apply_window_flags()
            self.show()
            _apply_win32_click_through(int(self.winId()), not unlocked)
            if unlocked:
                self.show_text("拖动此字幕条到合适位置，再从托盘取消勾选「解锁拖动定位」", "", "拖动模式", 12.0)
            else:
                self.save_anchor_position()
                self.show_text("字幕位置已锁定（点击穿透已开启）", "", "已锁定", 2.2)

        def _max_text_width(self) -> int:
            screen = QApplication.primaryScreen()
            screen_cap = int(screen.availableGeometry().width() * 0.86) if screen else 1360
            return max(480, min(int(self.cfg.hud.max_width), screen_cap) - 96)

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
            self.card.setStyleSheet(
                f"QFrame#subtitleCard {{"
                f"  background-color: rgba(15, 17, 23, {bg_a});"
                f"  border: 1px solid rgba(255, 255, 255, {border_a});"
                f"  border-radius: 12px;"
                f"}}"
            )
            self.accent_bar.setStyleSheet(
                f"background-color: {hud.accent_color}; border-radius: 2px;"
            )
            self.meta_label.setStyleSheet(
                "color: rgba(212, 212, 216, 175);"
                "font-family: 'Consolas', 'Microsoft YaHei UI', monospace;"
                "font-size: 11px;"
                "background: transparent;"
            )
            if self.primary_label.text():
                self._apply_label_font_and_text(
                    self.primary_label, self.primary_label.text(), hud.text_color, hud.font_size, bold=True
                )
            if self.secondary_label.text():
                sec_size = max(13, int(round(hud.font_size * 0.65)))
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
            h = max(hint.height(), 48)
            cx = geom.x() + int(geom.width() * self.cfg.hud.anchor_x)
            cy = geom.y() + int(geom.height() * self.cfg.hud.anchor_y)
            x = max(geom.x() + 16, min(geom.right() - w - 16, cx - w // 2))
            y = max(geom.y() + 16, min(geom.bottom() - h - 16, cy - h // 2))
            self.move(x, y)

        def save_anchor_position(self) -> None:
            screen = QApplication.primaryScreen()
            if screen is None:
                return
            geom = screen.availableGeometry()
            center = self.geometry().center()
            self.cfg.hud.anchor_x = round((center.x() - geom.x()) / max(1, geom.width()), 4)
            self.cfg.hud.anchor_y = round((center.y() - geom.y()) / max(1, geom.height()), 4)
            self.cfg.save(config_path)

        def show_event(self, event: SubtitleEvent) -> None:
            mode = self.cfg.hud.display_mode
            if event.is_draft and mode == DisplayMode.CHINESE_ONLY.value:
                return
            if not event.is_draft:
                m = event.metrics
                _append_log(
                    "SUB",
                    f"#{event.utterance_id} BUF={m.buf_ms:.0f}ms VAD={m.vad_wait_ms:.0f}ms ASR={m.asr_ms:.0f}ms "
                    f"LLM={m.translate_ms:.0f}ms 总计={m.total_ms:.0f}ms "
                    f"{'[CACHE] ' if m.cache_hit else ''}| 中: {event.translation} | 英: {event.original}",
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
                if event.provider == ProviderKind.FINGERPRINT:
                    badge = "指纹精翻"
                elif event.metrics.cache_hit:
                    badge = "⚡秒出"
                elif event.metrics.total_ms > 0:
                    badge = f"{event.metrics.total_ms / 1000.0:.1f}s"
            self.show_text(primary, secondary, badge, event.display_seconds)

        def show_text(self, primary: str, secondary: str, badge: str, duration_s: float) -> None:
            hud = self.cfg.hud
            self._apply_label_font_and_text(
                self.primary_label, primary, hud.text_color, hud.font_size, bold=True
            )
            if secondary and secondary.strip():
                sec_size = max(13, int(round(hud.font_size * 0.65)))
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

            if not self.isVisible():
                self.show()
                _apply_win32_click_through(int(self.winId()), not self._unlocked)

            self._has_content = True
            self._fade_anim.stop()
            self._fade_anim.setDuration(120)
            self._fade_anim.setStartValue(self.windowOpacity())
            self._fade_anim.setEndValue(1.0)
            self._fade_anim.start()
            self._hide_timer.start(int(max(1.5, duration_s) * 1000))

        def _fade_out(self) -> None:
            if self._unlocked:
                return
            self._has_content = False
            self._fade_anim.stop()
            self._fade_anim.setDuration(220)
            self._fade_anim.setStartValue(self.windowOpacity())
            self._fade_anim.setEndValue(0.0)
            self._fade_anim.start()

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
        """Compact settings dialog for display mode, model folder, MyCareer name, and audio."""

        def __init__(self, cfg: AppConfig, hud_win: SubtitleHudWindow, pipeline: SubtitlePipeline) -> None:
            super().__init__()
            self.cfg = cfg
            self.hud_win = hud_win
            self.pipeline = pipeline
            self.dir_changed = False
            self.setWindowTitle("NBA 2K27 实时字幕设置")
            self.setMinimumWidth(500)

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
            form.addRow("字体大小 (px):", self.font_spin)

            self.opacity_spin = QDoubleSpinBox()
            self.opacity_spin.setRange(0.0, 0.95)
            self.opacity_spin.setSingleStep(0.05)
            self.opacity_spin.setValue(cfg.hud.background_opacity)
            form.addRow("底板透明度:", self.opacity_spin)

            self.latency_check = QCheckBox("角落显示延迟耗时 (如 0.6s)")
            self.latency_check.setChecked(cfg.hud.show_latency_badge)
            form.addRow("", self.latency_check)

            dir_row = QHBoxLayout()
            self.data_dir_edit = QLineEdit(str(cfg.resolved_data_dir()))
            browse_btn = QPushButton("浏览...")
            browse_btn.clicked.connect(self._browse_dir)
            dir_row.addWidget(self.data_dir_edit, stretch=1)
            dir_row.addWidget(browse_btn)
            form.addRow("模型存放目录:", dir_row)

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
            form.addRow("音频监听设备:", self.device_combo)

            self.model_combo = QComboBox()
            self.model_combo.addItem("Qwen2.5-7B Q4（旗舰准确度，推荐 5070 Ti，约 4.4GB）", "qwen2.5-7b-q4")
            self.model_combo.addItem("Qwen2.5-3B Q4（均衡极速，默认，约 2.0GB）", "qwen2.5-3b-q4")
            self.model_combo.addItem("Qwen2.5-1.5B Q4（最省显存，约 1.1GB）", "qwen2.5-1.5b-q4")
            m_idx = self.model_combo.findData(cfg.translation.model_preset)
            if m_idx >= 0:
                self.model_combo.setCurrentIndex(m_idx)
            form.addRow("本地翻译模型:", self.model_combo)

            layout.addLayout(form)

            test_btn = QPushButton("发送一条测试字幕预览效果")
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
            self.cfg.hud.background_opacity = float(self.opacity_spin.value())
            self.cfg.hud.show_latency_badge = self.latency_check.isChecked()
            self.hud_win.apply_style()
            self.hud_win.show_event(
                SubtitleEvent(
                    utterance_id=0,
                    original="McGrady steps back from way downtown — BANG!",
                    translation="麦迪弧顶后撤步超远三分——一箭穿心！",
                    display_seconds=5.0,
                    metrics=LatencyMetrics(buf_ms=1800, vad_wait_ms=220, asr_ms=130, translate_ms=95, total_ms=445),
                )
            )

        def _apply_and_accept(self) -> None:
            new_dir = self.data_dir_edit.text().strip()
            if new_dir and Path(new_dir).expanduser().resolve() != self.cfg.resolved_data_dir():
                self.cfg.data_dir = str(Path(new_dir).expanduser().resolve())
                self.dir_changed = True
            self.cfg.hud.display_mode = str(self.mode_combo.currentData())
            self.cfg.hud.font_size = int(self.font_spin.value())
            self.cfg.hud.background_opacity = float(self.opacity_spin.value())
            self.cfg.hud.show_latency_badge = self.latency_check.isChecked()
            self.cfg.audio.device = str(self.device_combo.currentData())
            self.cfg.translation.model_preset = str(self.model_combo.currentData())
            chosen_season = str(self.season_combo.currentData())
            self.cfg.glossary.season_packs = [chosen_season] if chosen_season else []
            self.pipeline.glossary.set_mycareer_name(self.mc_en_edit.text(), self.mc_zh_edit.text())
            self.cfg.save(config_path)
            self.hud_win.apply_style()
            if self.dir_changed:
                QMessageBox.information(
                    self,
                    "模型目录已更改",
                    f"模型目录已保存到：\n{self.cfg.resolved_data_dir()}\n\n"
                    "重新启动程序（或点击托盘「检查并修复离线模型」）即可生效。",
                )
            self.accept()

    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)

    bridge = Bridge()
    hud = SubtitleHudWindow(config)
    pipeline = SubtitlePipeline(config)
    web_overlay: WebOverlayServer | None = None
    last_error = [""]

    if config.hud.enable_web_overlay:
        web_overlay = WebOverlayServer(config.hud)
        try:
            web_overlay.start()
            pipeline.add_subtitle_sink(web_overlay.publish)
        except OSError:
            web_overlay = None

    bridge.subtitle_received.connect(hud.show_event)
    pipeline.add_subtitle_sink(lambda ev: bridge.subtitle_received.emit(ev))

    tray = QSystemTrayIcon(_make_tray_icon(), app)
    tray.setToolTip("NBA 2K27 实时解说中文字幕")

    menu = QMenu()
    status_action = QAction("状态：初始化中...", menu)
    status_action.setEnabled(False)
    menu.addAction(status_action)
    menu.addSeparator()

    toggle_vis_action = QAction("隐藏 / 显示字幕条", menu)
    toggle_vis_action.triggered.connect(lambda: hud.setVisible(not hud.isVisible()))
    menu.addAction(toggle_vis_action)

    drag_action = QAction("解锁拖动定位", menu)
    drag_action.setCheckable(True)
    drag_action.triggered.connect(lambda checked: hud.set_unlocked(checked))
    menu.addAction(drag_action)

    bilingual_action = QAction("切换中英双语显示", menu)
    bilingual_action.setCheckable(True)
    bilingual_action.setChecked(config.hud.display_mode == DisplayMode.BILINGUAL.value)

    def _toggle_bilingual(checked: bool) -> None:
        config.hud.display_mode = DisplayMode.BILINGUAL.value if checked else DisplayMode.CHINESE_ONLY.value
        config.save(config_path)

    bilingual_action.triggered.connect(_toggle_bilingual)
    menu.addAction(bilingual_action)

    settings_action = QAction("设置与预览...", menu)
    settings_action.triggered.connect(lambda: SettingsDialog(config, hud, pipeline).exec())
    menu.addAction(settings_action)

    def _show_error_details() -> None:
        msg = last_error[0] or "当前没有启动报错。"
        QMessageBox.information(
            None,
            "运行状态与日志详情",
            f"{msg}\n\n模型目录：{config.resolved_data_dir()}\n日志文件：{_log_file_path()}",
        )

    err_action = QAction("查看报错详情 / 日志路径...", menu)
    err_action.triggered.connect(_show_error_details)
    menu.addAction(err_action)

    if web_overlay is not None:
        obs_action = QAction(f"OBS 浏览器源: {web_overlay.url}", menu)
        obs_action.setEnabled(False)
        menu.addAction(obs_action)

    menu.addSeparator()
    quit_action = QAction("退出", menu)

    def _shutdown() -> None:
        pipeline.stop()
        if web_overlay is not None:
            web_overlay.stop()
        tray.hide()
        app.quit()

    quit_action.triggered.connect(_shutdown)
    menu.addAction(quit_action)

    tray.setContextMenu(menu)
    tray.show()

    def _on_status(msg: str) -> None:
        _append_log("INFO", msg)
        short = msg if len(msg) <= 46 else msg[:43] + "..."
        status_action.setText(f"状态：{short}")

    def _on_startup_failed(full_err: str) -> None:
        last_error[0] = full_err
        _append_log("ERROR", full_err)
        status_action.setText("状态：启动失败（点下方「查看报错详情」）")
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
    pipeline.add_status_sink(lambda msg: bridge.status_received.emit(msg))

    def _start_pipeline_async() -> None:
        def _worker() -> None:
            try:
                pipeline.start()
            except Exception as exc:
                _append_log("TRACE", traceback.format_exc())
                bridge.startup_failed.emit(str(exc))

        threading.Thread(target=_worker, name="pipeline-starter", daemon=True).start()

    def _prompt_and_download() -> None:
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
