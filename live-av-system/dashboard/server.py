"""
dashboard/server.py
-------------------
FastAPI + WebSocket server for the live AV system dashboard.

Runs on port 8080 in a background thread alongside the main pipeline.
The main loop calls broadcaster.broadcast(frame_data) after every frame;
the server fans that out to all connected WebSocket clients.

Usage (from main.py):
    from dashboard.server import DashboardBroadcaster
    broadcaster = DashboardBroadcaster()
    broadcaster.start()          # starts uvicorn in a daemon thread
    broadcaster.broadcast(data)  # call from the main loop (sync-safe)
"""

import asyncio
import json
import logging
import threading
from pathlib import Path
from typing import Any, Callable, Optional

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

logger = logging.getLogger(__name__)

_HTML_PATH   = Path(__file__).parent / "index.html"
_VIDEOS_PATH = Path(__file__).parent.parent / "data" / "videos"
_AUDIO_PATH  = Path(__file__).parent.parent   # project root — test_song.mp3 lives here

# ---------------------------------------------------------------------------
# FastAPI app — created at module level so uvicorn can reference it
# ---------------------------------------------------------------------------

app = FastAPI(title="Live AV Dashboard")

# Serve video files at /videos/<filename>
# Must be mounted BEFORE the wildcard HTML route.
if _VIDEOS_PATH.is_dir():
    app.mount("/videos", StaticFiles(directory=str(_VIDEOS_PATH)), name="videos")

# Serve audio files (test_song.mp3, etc.) from the project root at /audio/
app.mount("/audio", StaticFiles(directory=str(_AUDIO_PATH)), name="audio")

# ---------------------------------------------------------------------------
# Connection manager
# ---------------------------------------------------------------------------

class _ConnectionManager:
    """Tracks connected WebSocket clients and broadcasts messages."""

    def __init__(self) -> None:
        self._clients: list[WebSocket] = []
        self._lock = asyncio.Lock()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        async with self._lock:
            self._clients.append(ws)
        logger.debug("Dashboard client connected (%d total)", len(self._clients))

    async def disconnect(self, ws: WebSocket) -> None:
        async with self._lock:
            self._clients = [c for c in self._clients if c is not ws]
        logger.debug("Dashboard client disconnected (%d remaining)", len(self._clients))

    async def broadcast(self, message: str) -> None:
        """Send a JSON string to all connected clients, drop dead ones."""
        async with self._lock:
            live: list[WebSocket] = []
            for client in self._clients:
                try:
                    await client.send_text(message)
                    live.append(client)
                except Exception:
                    pass  # client disconnected mid-send
            self._clients = live


_manager = _ConnectionManager()

# Seek callback — set by main.py after the receiver is created.
# Called with position_seconds (float) whenever the browser sends a seek event.
_seek_callback: Optional[Callable[[float], None]] = None


def set_seek_callback(fn: Callable[[float], None]) -> None:
    """Register the function to call when the browser requests a seek."""
    global _seek_callback
    _seek_callback = fn


# ---------------------------------------------------------------------------
# HTTP routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    """Serve the single-page dashboard."""
    html = _HTML_PATH.read_text(encoding="utf-8")
    return HTMLResponse(content=html)


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    await _manager.connect(ws)
    try:
        while True:
            text = await ws.receive_text()
            try:
                msg = json.loads(text)
                if msg.get("type") == "seek" and _seek_callback is not None:
                    _seek_callback(float(msg["position"]))
            except Exception:
                pass  # malformed message — ignore
    except WebSocketDisconnect:
        await _manager.disconnect(ws)
    except Exception:
        await _manager.disconnect(ws)


# ---------------------------------------------------------------------------
# DashboardBroadcaster — the public API used by main.py
# ---------------------------------------------------------------------------

class DashboardBroadcaster:
    """
    Starts uvicorn in a background daemon thread and provides a thread-safe
    broadcast() method that can be called from the synchronous main loop.

    Parameters
    ----------
    host : str
        Host to bind to (default: "0.0.0.0")
    port : int
        Port to listen on (default: 8080)
    """

    def __init__(self, host: str = "0.0.0.0", port: int = 8080) -> None:
        self._host = host
        self._port = port
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        # Switch log kept server-side so late-joining clients get history
        self._switch_log: list[dict] = []

    def start(self) -> None:
        """Launch uvicorn in a background daemon thread."""
        self._thread = threading.Thread(
            target=self._run_server,
            daemon=True,
            name="dashboard-server",
        )
        self._thread.start()
        logger.info(
            "Dashboard server starting at http://%s:%d", self._host, self._port
        )

    def _run_server(self) -> None:
        """Entry point for the background thread — runs the uvicorn event loop."""
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)

        config = uvicorn.Config(
            app=app,
            host=self._host,
            port=self._port,
            loop="none",          # we manage the loop ourselves
            log_level="warning",  # suppress uvicorn's own access logs
        )
        server = uvicorn.Server(config)
        self._loop.run_until_complete(server.serve())

    def broadcast(self, frame_data: dict[str, Any]) -> None:
        """
        Thread-safe broadcast from the synchronous main loop.

        frame_data keys expected:
            mel_rows     : list[list[float]]  — downsampled mel spectrogram (H×W)
            genre        : str
            mood         : str
            confidence   : float
            gtzan_label  : str
            bpm          : float
            tempo        : str
            stable_genre : str
            smoothing_window : list[str]      — last N genre predictions
            current_video : str | None
            switched     : bool
            timestamp    : str               — ISO-8601
            status       : dict              — pipeline status flags
        """
        if self._loop is None or not self._loop.is_running():
            return  # server not ready yet — silently drop

        # Append to switch log if this frame triggered a video switch
        if frame_data.get("switched"):
            entry = {
                "ts": frame_data.get("timestamp", ""),
                "video": frame_data.get("current_video", ""),
                "genre": frame_data.get("stable_genre", ""),
                "mood": frame_data.get("mood", ""),
                "bpm": frame_data.get("bpm", 0),
            }
            self._switch_log.append(entry)
            self._switch_log = self._switch_log[-20:]  # keep last 20

        payload = {**frame_data, "switch_log": self._switch_log[-5:]}
        message = json.dumps(payload, default=str)

        asyncio.run_coroutine_threadsafe(
            _manager.broadcast(message),
            self._loop,
        )
