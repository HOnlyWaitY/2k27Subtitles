"""Tests for WebOverlayServer SSE broadcasting and CLI commands."""

import httpx

from nba2k_subtitles.__main__ import main
from nba2k_subtitles.config import HudConfig
from nba2k_subtitles.types import SubtitleEvent
from nba2k_subtitles.ui.web_overlay import WebOverlayServer


def test_web_overlay_serves_html_and_publishes():
    hud_cfg = HudConfig(web_overlay_port=0)
    srv = WebOverlayServer(hud_cfg)
    srv.start()
    try:
        resp = httpx.get(srv.url, timeout=2.0)
        assert resp.status_code == 200
        assert "NBA 2K27" in resp.text
        # Publishing with no connected SSE clients must be a clean no-op.
        srv.publish(SubtitleEvent(1, "Bang!", "有了！一箭穿心！"))
    finally:
        srv.stop()


def test_cli_doctor_and_devices_exit_zero():
    assert main(["doctor"]) == 0
    assert main(["devices"]) == 0
