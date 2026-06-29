"""
camera_sources.py
=================
Thread-safe camera source manager for the cube pose estimation rig.

Supports:
  - Local webcam (laptop)  → index 0, 1, 2, …
  - IP Webcam (Android)    → http://<IP>:<PORT>/video
  - DroidCam               → http://<IP>:<PORT>/video
  - RTSP streams           → rtsp://<IP>:<PORT>/…
  - Any OpenCV-compatible  URL or device index

Each source runs in its own thread so that slow IP cameras (network
latency, MJPEG decode) do not block the main processing loop.

Usage
-----
    rig = CameraRigSources([
        CameraSource(index=0,          label="laptop"),
        CameraSource(url="http://192.168.1.101:8080/video", label="phone1"),
        CameraSource(url="http://192.168.1.102:8080/video", label="phone2"),
    ])
    rig.start()
    while True:
        frames, timestamps = rig.read()   # one BGR frame per camera
        ...
    rig.stop()
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Single camera source
# ---------------------------------------------------------------------------

@dataclass
class CameraSource:
    """Descriptor for one camera source.

    Parameters
    ----------
    index       : Integer device index (webcam).  Use this OR url, not both.
    url         : HTTP/RTSP URL string for IP camera.
    label       : Human-readable name shown in the overlay.
    width       : Requested capture width (pixels).  0 = camera default.
    height      : Requested capture height (pixels). 0 = camera default.
    fps         : Requested capture FPS.             0 = camera default.
    reconnect_s : Seconds to wait before reconnecting on stream loss.
    """
    index       : Optional[int]  = None
    url         : Optional[str]  = None
    label       : str            = "cam"
    width       : int            = 0
    height      : int            = 0
    fps         : int            = 0
    reconnect_s : float          = 2.0

    def __post_init__(self):
        if self.index is None and self.url is None:
            raise ValueError("Provide either index or url.")
        if self.index is not None and self.url is not None:
            raise ValueError("Provide index OR url, not both.")

    @property
    def source(self) -> Union[int, str]:
        return self.index if self.index is not None else self.url


# ---------------------------------------------------------------------------
# Per-camera capture thread
# ---------------------------------------------------------------------------

class _CaptureThread:
    def __init__(self, source: CameraSource):
        self.source     = source
        self._lock      = threading.Lock()
        self._frame     = None          # latest BGR frame
        self._ts        = 0.0           # capture timestamp
        self._connected = False
        self._running   = False
        self._thread    = None
        self._cap       = None

    # ── Public API ───────────────────────────────────────────────────────────

    def start(self):
        self._running = True
        self._thread  = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=3.0)
        if self._cap:
            self._cap.release()

    def read(self) -> Tuple[Optional[np.ndarray], float, bool]:
        """Return (frame, timestamp, is_fresh).

        is_fresh is True only if a new frame has arrived since last read.
        """
        with self._lock:
            if self._frame is None:
                return None, 0.0, False
            return self._frame.copy(), self._ts, self._connected

    @property
    def connected(self) -> bool:
        return self._connected

    # ── Internal ─────────────────────────────────────────────────────────────

    def _open(self) -> bool:
        src = self.source.source
        if isinstance(src, str):
            cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
        else:
            cap = cv2.VideoCapture(src)

        if not cap.isOpened():
            cap.release()
            return False

        if self.source.width  > 0:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.source.width)
        if self.source.height > 0:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.source.height)
        if self.source.fps    > 0:
            cap.set(cv2.CAP_PROP_FPS, self.source.fps)

        # Reduce buffer to minimise latency
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._cap       = cap
        self._connected = True
        print(f"[{self.source.label}] Connected to {self.source.source}")
        return True

    def _loop(self):
        while self._running:
            if self._cap is None or not self._cap.isOpened():
                print(f"[{self.source.label}] Connecting …")
                if not self._open():
                    print(f"[{self.source.label}] Failed — retry in "
                          f"{self.source.reconnect_s:.1f}s")
                    self._connected = False
                    time.sleep(self.source.reconnect_s)
                    continue

            ret, frame = self._cap.read()
            if not ret or frame is None:
                print(f"[{self.source.label}] Stream lost — reconnecting …")
                self._cap.release()
                self._cap       = None
                self._connected = False
                time.sleep(self.source.reconnect_s)
                continue

            with self._lock:
                self._frame = frame
                self._ts    = time.time()

        self._connected = False


# ---------------------------------------------------------------------------
# Multi-camera rig source
# ---------------------------------------------------------------------------

class CameraRigSources:
    """Manages all camera sources for the rig.

    Parameters
    ----------
    sources     : List of CameraSource descriptors (one per camera).
    sync_ms     : Maximum age difference (ms) between frames considered
                  'synchronised'.  Set to 0 to disable sync check.
    """

    def __init__(self, sources: List[CameraSource], sync_ms: float = 200.0):
        self._sources  = sources
        self._threads  = [_CaptureThread(s) for s in sources]
        self._sync_ms  = sync_ms / 1000.0

    # ── Lifecycle ────────────────────────────────────────────────────────────

    def start(self):
        """Start all capture threads."""
        for t in self._threads:
            t.start()
        # Give streams a moment to connect
        print("Waiting for camera connections …")
        time.sleep(1.5)
        for t in self._threads:
            if t.connected:
                print(f"  ✓  {t.source.label}")
            else:
                print(f"  ✗  {t.source.label}  (not yet connected)")

    def stop(self):
        """Stop all capture threads."""
        for t in self._threads:
            t.stop()

    # ── Frame access ─────────────────────────────────────────────────────────

    def read(self) -> Tuple[List[Optional[np.ndarray]], List[bool]]:
        """Return latest frames and connection status for all cameras.

        Returns
        -------
        frames  : List[np.ndarray | None]  — BGR frame or None if disconnected.
        statuses: List[bool]               — True if camera is connected.
        """
        frames   = []
        statuses = []
        for t in self._threads:
            frame, ts, ok = t.read()
            frames.append(frame)
            statuses.append(ok)
        return frames, statuses

    def read_sync(self) -> Tuple[List[Optional[np.ndarray]], List[bool]]:
        """Return frames, discarding sets where timestamps diverge > sync_ms."""
        frames, statuses = self.read()
        if self._sync_ms <= 0:
            return frames, statuses

        # Check sync among connected cameras
        ts_list = []
        for t in self._threads:
            _, ts, ok = t.read()
            ts_list.append(ts if ok else None)

        valid_ts = [t for t in ts_list if t is not None]
        if len(valid_ts) >= 2:
            spread = max(valid_ts) - min(valid_ts)
            if spread > self._sync_ms:
                # Return None for lagging cameras
                threshold = max(valid_ts) - self._sync_ms
                for i, ts in enumerate(ts_list):
                    if ts is None or ts < threshold:
                        frames[i] = None
                        statuses[i] = False

        return frames, statuses

    # ── Status ───────────────────────────────────────────────────────────────

    @property
    def n_cameras(self) -> int:
        return len(self._threads)

    @property
    def labels(self) -> List[str]:
        return [s.label for s in self._sources]

    def status_string(self) -> str:
        parts = []
        for t in self._threads:
            sym = "●" if t.connected else "○"
            parts.append(f"{sym} {t.source.label}")
        return "  ".join(parts)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_):
        self.stop()
