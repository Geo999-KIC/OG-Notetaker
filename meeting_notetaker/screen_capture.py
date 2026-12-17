"""Capture stable presentation frames and manual bookmarks at native resolution."""

from __future__ import annotations

import ctypes
import logging
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from .capture_area import CaptureArea, monitors

import numpy as np
from PIL import Image, ImageGrab

_SKIP_WINDOW_KEYWORDS = (
    "1password",
    "bitwarden",
    "keepass",
    "lastpass",
    "dashlane",
    "windows security",
    "credential",
)


@dataclass(frozen=True)
class CapturedScreenshot:
    timestamp_seconds: float
    timestamp_label: str
    filename: str
    path: str
    window_title: str
    kind: str = "auto"


def _get_foreground_window_title() -> str:
    if sys.platform != "win32":
        return ""
    try:
        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return ""
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return ""
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        return buf.value.strip()
    except Exception:
        return ""


def _should_skip_window(title: str) -> bool:
    low = title.lower()
    return any(kw in low for kw in _SKIP_WINDOW_KEYWORDS)


def _format_file_timestamp(seconds: float) -> tuple[str, str]:
    total = max(0, int(round(seconds)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}h{m:02d}m{s:02d}s", f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}m{s:02d}s", f"{m:02d}:{s:02d}"


def _thumb_array(img: Image.Image) -> np.ndarray:
    small = img.convert("L").resize((256, 144), Image.Resampling.BILINEAR)
    return np.asarray(small, dtype=np.float32)


def compute_frame_diff(prev_thumb: np.ndarray, curr_thumb: np.ndarray) -> float:
    """Return normalized mean absolute difference in [0.0, 1.0]."""
    return float(np.mean(np.abs(curr_thumb - prev_thumb)) / 255.0)


def _changed(previous: np.ndarray, current: np.ndarray, threshold: float) -> bool:
    # Compare 16x16 tiles as well as the whole screen to retain small drawing edits.
    delta = np.abs(current - previous) / 255.0
    tiles = delta.reshape(9, 16, 16, 16).mean(axis=(1, 3))
    return bool(delta.mean() >= threshold or tiles.max() >= 0.14)


class ScreenCaptureMonitor:
    """Background watcher that captures timestamped screenshots on visual changes."""

    def __init__(
        self,
        output_dir: Path,
        start_monotonic: float,
        interval_seconds: float = 1.0,
        min_gap_seconds: float = 2.0,
        change_threshold: float = 0.025,
        max_screenshots: int = 120,
        area: CaptureArea = CaptureArea(),
        on_warning: Callable[[str], None] | None = None,
    ) -> None:
        self.output_dir = output_dir
        self.start_monotonic = start_monotonic
        self.interval_seconds = interval_seconds
        self.min_gap_seconds = min_gap_seconds
        self.change_threshold = change_threshold
        self.max_screenshots = max_screenshots

        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.area = area
        self.on_warning = on_warning
        self.paused = False
        self._last_sample: np.ndarray | None = None
        self._saved: list[np.ndarray] = []
        self._auto_count = 0
        self._last_saved_monotonic: float = 0.0
        self.captures: list[CapturedScreenshot] = []

    def start(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> list[CapturedScreenshot]:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        with self._lock:
            return list(self.captures)

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            self.paused = paused
            self._last_sample = None

    def capture_now(self, force: bool = True, kind: str = "manual") -> CapturedScreenshot | None:
        try:
            with self._lock:
                if self.paused or self._stop_event.is_set():
                    return None
                return self._capture(force, kind)
        except Exception as exc:
            logging.warning("Screen capture paused", exc_info=True)
            self.set_paused(True)
            if self.on_warning:
                self.on_warning(f"{exc}. Check the capture area and resume screenshots.")
            return None

    def _capture(self, force: bool, kind: str) -> CapturedScreenshot | None:
        title = _get_foreground_window_title()
        if _should_skip_window(title):
            self._last_sample = None
            return None

        bounds = self.area.bounds(monitors())
        img = ImageGrab.grab(bbox=bounds, all_screens=True)
        if self.area.bounds(monitors()) != bounds:
            raise ValueError("Display layout changed during capture")
        if _should_skip_window(_get_foreground_window_title()):
            self._last_sample = None
            return None
        now = time.monotonic()
        elapsed = max(0.0, now - self.start_monotonic)
        thumb = _thumb_array(img)
        previous = self._last_sample
        self._last_sample = thumb
        if not force:
            if previous is None or _changed(previous, thumb, 0.012):
                return None
            if now - self._last_saved_monotonic < self.min_gap_seconds:
                return None
            # Allow an additional hour's worth of frames for each hour of a long call.
            if self._auto_count >= self.max_screenshots * (1 + int(elapsed // 3600)):
                return None
            if any(not _changed(old, thumb, self.change_threshold) for old in reversed(self._saved)):
                return None
            kind = "auto"

        file_ts, label_ts = _format_file_timestamp(elapsed)
        stem = file_ts if kind == "auto" else f"{file_ts}_{kind}"
        path = self.output_dir / f"{stem}.jpg"
        suffix = 1
        while path.exists():
            path = self.output_dir / f"{stem}_{suffix}.jpg"
            suffix += 1

        self.output_dir.mkdir(parents=True, exist_ok=True)
        img.convert("RGB").save(path, format="JPEG", quality=94, subsampling=0)
        self._last_saved_monotonic = now
        self._saved.append(thumb)
        self._saved = self._saved[-240:]
        if not force:
            self._auto_count += 1
        cap = CapturedScreenshot(round(elapsed, 2), label_ts, path.name, str(path), "", kind)
        self.captures.append(cap)
        return cap

    def _run_loop(self) -> None:
        # Capture initial screen shortly after recording starts
        if not self._stop_event.wait(1.0):
            self.capture_now(force=False)
        while not self._stop_event.wait(self.interval_seconds):
            self.capture_now(force=False)

    def to_metadata_list(self) -> list[dict[str, object]]:
        with self._lock:
            return [asdict(c) for c in self.captures]
