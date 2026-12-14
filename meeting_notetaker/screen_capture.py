"""Change-detected meeting screenshot capture synchronized with audio recording.

Monitors the primary screen while a meeting is being recorded and saves crisp,
timestamped JPEG keyframes only when meaningful visual changes occur (new slide,
shared document, chart, or drawing) while skipping sensitive password managers.
"""

from __future__ import annotations

import ctypes
import logging
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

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
    small = img.convert("L").resize((64, 36), Image.Resampling.BILINEAR)
    return np.asarray(small, dtype=np.float32)


def compute_frame_diff(prev_thumb: np.ndarray, curr_thumb: np.ndarray) -> float:
    """Return normalized mean absolute difference in [0.0, 1.0]."""
    return float(np.mean(np.abs(curr_thumb - prev_thumb)) / 255.0)


def _save_resized_jpeg(img: Image.Image, out_path: Path, max_width: int = 1280, quality: int = 80) -> None:
    rgb = img.convert("RGB")
    if rgb.width > max_width:
        ratio = max_width / float(rgb.width)
        new_h = max(1, int(round(rgb.height * ratio)))
        rgb = rgb.resize((max_width, new_h), Image.Resampling.LANCZOS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rgb.save(str(out_path), format="JPEG", quality=quality, optimize=True)


class ScreenCaptureMonitor:
    """Background watcher that captures timestamped screenshots on visual changes."""

    def __init__(
        self,
        output_dir: Path,
        start_monotonic: float,
        interval_seconds: float = 4.0,
        min_gap_seconds: float = 10.0,
        change_threshold: float = 0.06,
        max_screenshots: int = 120,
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
        self._last_thumb: np.ndarray | None = None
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

    def capture_now(self, force: bool = True) -> CapturedScreenshot | None:
        """Grab one frame; save if forced or if screen changed above threshold."""
        try:
            title = _get_foreground_window_title()
            if _should_skip_window(title):
                return None

            img = ImageGrab.grab(all_screens=False)
            now = time.monotonic()
            thumb = _thumb_array(img)

            with self._lock:
                if len(self.captures) >= self.max_screenshots and not force:
                    return None

                should_save = force or self._last_thumb is None
                if not should_save and self._last_thumb is not None:
                    elapsed_since_last = now - self._last_saved_monotonic
                    if elapsed_since_last >= self.min_gap_seconds:
                        diff = compute_frame_diff(self._last_thumb, thumb)
                        should_save = diff >= self.change_threshold

                if not should_save:
                    return None

                elapsed = max(0.0, now - self.start_monotonic)
                file_ts, label_ts = _format_file_timestamp(elapsed)
                filename = f"{file_ts}.jpg"
                out_path = self.output_dir / filename
                # Avoid rare collision on rapid manual snaps
                suffix = 1
                while out_path.exists():
                    filename = f"{file_ts}_{suffix}.jpg"
                    out_path = self.output_dir / filename
                    suffix += 1

                _save_resized_jpeg(img, out_path)
                self._last_thumb = thumb
                self._last_saved_monotonic = now

                cap = CapturedScreenshot(
                    timestamp_seconds=round(elapsed, 2),
                    timestamp_label=label_ts,
                    filename=filename,
                    path=str(out_path),
                    window_title=title,
                )
                self.captures.append(cap)
                return cap
        except Exception:
            logging.debug("Screen capture tick skipped", exc_info=True)
            return None

    def _run_loop(self) -> None:
        # Capture initial screen shortly after recording starts
        if not self._stop_event.wait(1.0):
            self.capture_now(force=False)
        while not self._stop_event.wait(self.interval_seconds):
            self.capture_now(force=False)

    def to_metadata_list(self) -> list[dict[str, object]]:
        with self._lock:
            return [asdict(c) for c in self.captures]
