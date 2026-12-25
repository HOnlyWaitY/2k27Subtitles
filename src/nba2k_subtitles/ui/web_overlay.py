"""Lightweight zero-dependency local HTTP + SSE subtitle overlay for OBS / browser.

Inspired by Veyra-NRVideo's `gamesub/web.py`: lets users optionally point an OBS
Browser Source at `http://127.0.0.1:8765` to capture clean transparent subtitles
alongside gameplay recordings.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import queue
import threading

from ..config import HudConfig
from ..types import DisplayMode, SubtitleEvent

_HTML_TEMPLATE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>NBA 2K27 实时解说字幕</title>
<style>
  html, body {
    margin: 0; padding: 0; width: 100%; height: 100%;
    background: transparent; overflow: hidden;
    font-family: "Microsoft YaHei UI", "PingFang SC", sans-serif;
  }
  .stage {
    position: fixed; left: 50%; bottom: 8%;
    transform: translateX(-50%);
    max-width: min(92vw, 1360px);
    display: flex; justify-content: center;
    pointer-events: none;
  }
  .card {
    display: flex; align-items: stretch; gap: 12px;
    padding: 9px 18px 9px 14px;
    border-radius: 12px;
    background: rgba(15, 17, 23, __ALPHA__);
    border: 1px solid rgba(255, 255, 255, 0.12);
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.38);
    opacity: 0; transform: translateY(6px);
    transition: opacity 140ms ease, transform 140ms ease;
    max-width: 100%;
  }
  .card.visible { opacity: 1; transform: translateY(0); }
  .accent {
    width: 4px; border-radius: 4px; background: __ACCENT__; flex-shrink: 0;
  }
  .body { display: flex; flex-direction: column; gap: 3px; min-width: 0; }
  .primary {
    color: #FAFAFA; font-size: __FONTSIZE__px; line-height: 1.3;
    font-weight: 500; letter-spacing: 0.2px;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    text-shadow: 0 1px 4px rgba(0, 0, 0, 0.85);
  }
  .secondary {
    color: #D4D4D8; font-size: calc(__FONTSIZE__px * 0.65); line-height: 1.25;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    text-shadow: 0 1px 3px rgba(0, 0, 0, 0.85);
  }
</style>
</head>
<body>
<div class="stage">
  <div id="card" class="card">
    <div class="accent"></div>
    <div class="body">
      <div id="primary" class="primary"></div>
      <div id="secondary" class="secondary" style="display:none"></div>
    </div>
  </div>
</div>
<script>
  const card = document.getElementById('card');
  const primary = document.getElementById('primary');
  const secondary = document.getElementById('secondary');
  let hideTimer = null;
  const es = new EventSource('/events');
  es.onmessage = (ev) => {
    const data = JSON.parse(ev.data);
    if (!data.primary) return;
    primary.textContent = data.primary;
    if (data.secondary) {
      secondary.textContent = data.secondary;
      secondary.style.display = 'block';
    } else {
      secondary.style.display = 'none';
    }
    card.classList.add('visible');
    if (hideTimer) clearTimeout(hideTimer);
    hideTimer = setTimeout(() => card.classList.remove('visible'), (data.display_seconds || 4.5) * 1000);
  };
</script>
</body>
</html>
"""


class WebOverlayServer:
    """Broadcasts SubtitleEvents over Server-Sent Events on localhost."""

    def __init__(self, hud_config: HudConfig, host: str = "127.0.0.1") -> None:
        self.hud_config = hud_config
        self.host = host
        self.port = int(hud_config.web_overlay_port)
        self._clients_lock = threading.Lock()
        self._clients: set[queue.Queue[str]] = set()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self) -> None:
        if self._server is not None:
            return
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                return

            def do_GET(self):  # noqa: N802
                if self.path == "/" or self.path.startswith("/?"):
                    html = (
                        _HTML_TEMPLATE.replace("__ALPHA__", f"{parent.hud_config.background_opacity:.2f}")
                        .replace("__ACCENT__", parent.hud_config.accent_color)
                        .replace("__FONTSIZE__", str(parent.hud_config.font_size))
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html)))
                    self.end_headers()
                    self.wfile.write(html)
                elif self.path == "/events":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()
                    q: queue.Queue[str] = queue.Queue(maxsize=32)
                    with parent._clients_lock:
                        parent._clients.add(q)
                    try:
                        while True:
                            try:
                                payload = q.get(timeout=15.0)
                                self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                                self.wfile.flush()
                            except queue.Empty:
                                self.wfile.write(b": keepalive\n\n")
                                self.wfile.flush()
                    except Exception:
                        pass
                    finally:
                        with parent._clients_lock:
                            parent._clients.discard(q)
                else:
                    self.send_response(404)
                    self.end_headers()

        self._server = ThreadingHTTPServer((self.host, self.port), Handler)
        self._server.daemon_threads = True
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, name="web-overlay", daemon=True)
        self._thread.start()

    def publish(self, event: SubtitleEvent) -> None:
        if event.is_draft and self.hud_config.display_mode == DisplayMode.CHINESE_ONLY.value:
            return
        mode = self.hud_config.display_mode
        if mode == DisplayMode.ENGLISH_ONLY.value:
            primary, secondary = event.original, ""
        elif mode == DisplayMode.BILINGUAL.value:
            primary = event.translation or event.original
            secondary = event.original if event.translation else ""
        else:
            primary = event.translation
            secondary = ""
        if not primary:
            return

        payload = json.dumps(
            {
                "id": event.utterance_id,
                "primary": primary,
                "secondary": secondary,
                "display_seconds": event.display_seconds,
                "total_ms": event.metrics.total_ms,
                "cache_hit": event.metrics.cache_hit,
            },
            ensure_ascii=False,
        )
        with self._clients_lock:
            clients = list(self._clients)
        for q in clients:
            try:
                if q.full():
                    q.get_nowait()
                q.put_nowait(payload)
            except Exception:
                pass

    def stop(self) -> None:
        srv, self._server = self._server, None
        if srv is not None:
            try:
                srv.shutdown()
                srv.server_close()
            except Exception:
                pass
