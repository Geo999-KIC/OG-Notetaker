r"""Windows System Tray application for 1-click & global hotkey meeting recording.

Launch silently with pythonw.exe (no PowerShell/console window):
  .venv\Scripts\pythonw.exe -m meeting_notetaker.tray
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import json
import logging
from logging.handlers import RotatingFileHandler
import os
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any

import pystray
from PIL import Image, ImageDraw

from .capture_area import CaptureArea, choose_region, enable_dpi_awareness, monitors
from .config import DEFAULT_CONFIG, write_json_atomic
from .notion_sync import sync_markdown_note_to_notion
from .recorder import record_meeting
from .summarizer import process_recording_session

# Win32 constants for global hotkey & single-instance mutex
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_NOREPEAT = 0x4000
WM_HOTKEY = 0x0312
WM_QUIT = 0x0012
HOTKEY_ID = 1001
ERROR_ALREADY_EXISTS = 183

HOTKEY_CANDIDATES = [
    ("Ctrl+Alt+N", MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, 0x4E),          # N (Note-taker)
    ("Alt+Shift+R", MOD_ALT | MOD_SHIFT | MOD_NOREPEAT, 0x52),           # R (Record)
    ("Ctrl+Alt+M", MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, 0x4D),          # M (Meeting)
    ("Ctrl+Shift+Alt+R", MOD_CONTROL | MOD_SHIFT | MOD_ALT | MOD_NOREPEAT, 0x52),
    ("Ctrl+Alt+R", MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, 0x52),
]

STARTUP_LINK_NAME = "Meeting Note-Taker.lnk"


class _LoggerStream:
    """File-like stream so print()/stderr calls under pythonw.exe log safely."""

    def __init__(self, level: int) -> None:
        self.level = level

    def write(self, message: str) -> int:
        text = message.strip()
        if text:
            logging.log(self.level, text)
        return len(message)

    def flush(self) -> None:
        return None

    def isatty(self) -> bool:
        return False


def _setup_logging() -> Path:
    DEFAULT_CONFIG.ensure_dirs()
    log_path = DEFAULT_CONFIG.logs_dir / "tray.log"
    handler = RotatingFileHandler(
        str(log_path),
        maxBytes=2 * 1024 * 1024,  # 2 MB per log file
        backupCount=3,
        encoding="utf-8",
    )
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    # Under pythonw.exe on Windows, stdout/stderr are None; bind them to the log file
    if sys.stdout is None:
        sys.stdout = _LoggerStream(logging.INFO)  # type: ignore[assignment]
    if sys.stderr is None:
        sys.stderr = _LoggerStream(logging.WARNING)  # type: ignore[assignment]
    return log_path


def _acquire_single_instance_mutex() -> Any:
    """Prevent launching duplicate tray icons."""
    if sys.platform != "win32":
        return True
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.CreateMutexW(None, False, "Local\\AntigravityMeetingNoteTakerTray")
    if kernel32.GetLastError() == ERROR_ALREADY_EXISTS:
        return None
    return handle


def _detect_active_platform() -> str:
    """Passively inspect open window titles to tag notes as teams or google-meet."""
    if sys.platform != "win32":
        return "teams-or-meet"
    user32 = ctypes.windll.user32
    titles: list[str] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def _enum_cb(hwnd: int, _lparam: int) -> bool:
        if user32.IsWindowVisible(hwnd):
            length = user32.GetWindowTextLengthW(hwnd)
            if length > 0:
                buf = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, buf, length + 1)
                titles.append(buf.value.lower())
        return True

    try:
        user32.EnumWindows(_enum_cb, 0)
    except Exception:
        return "teams-or-meet"

    for t in titles:
        if "meet -" in t or "google meet" in t:
            return "google-meet"
    for t in titles:
        if "microsoft teams" in t or "| teams" in t:
            return "teams"
    return "teams-or-meet"


def _startup_shortcut_path() -> Path:
    appdata = os.environ.get("APPDATA", "")
    return Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup" / STARTUP_LINK_NAME


def _create_shortcut(lnk_path: Path) -> None:
    pythonw = DEFAULT_CONFIG.root_dir / ".venv" / "Scripts" / "pythonw.exe"
    target = str(pythonw if pythonw.exists() else Path(sys.executable))
    workdir = str(DEFAULT_CONFIG.root_dir)
    ps_script = (
        f'$ws = New-Object -ComObject WScript.Shell; '
        f'$s = $ws.CreateShortcut("{lnk_path}"); '
        f'$s.TargetPath = "{target}"; '
        f'$s.Arguments = "-m meeting_notetaker.tray"; '
        f'$s.WorkingDirectory = "{workdir}"; '
        f'$s.Description = "Local Meeting Note-Taker (MS Teams & Google Meet)"; '
        f'$s.Save()'
    )
    subprocess.run(
        ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps_script],
        check=True,
        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
    )


def _is_autostart_enabled() -> bool:
    return _startup_shortcut_path().exists()


def _toggle_autostart() -> bool:
    lnk = _startup_shortcut_path()
    if lnk.exists():
        lnk.unlink(missing_ok=True)
        return False
    lnk.parent.mkdir(parents=True, exist_ok=True)
    _create_shortcut(lnk)
    return True


def _make_icon_image(state: str) -> Image.Image:
    """Draw a crisp 64x64 tray icon for idle / recording / processing states."""
    size = 64
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    if state == "recording":
        bg = (220, 38, 38, 255)  # Bright red
        ring = (254, 202, 202, 255)
        draw.ellipse((4, 4, 60, 60), fill=bg, outline=ring, width=4)
        # White stop-square inside red circle
        draw.rounded_rectangle((22, 22, 42, 42), radius=4, fill=(255, 255, 255, 255))
    elif state == "processing":
        bg = (217, 119, 6, 255)  # Amber
        ring = (253, 230, 138, 255)
        draw.ellipse((4, 4, 60, 60), fill=bg, outline=ring, width=4)
        # Three white processing dots
        for cx in (20, 32, 44):
            draw.ellipse((cx - 4, 28, cx + 4, 36), fill=(255, 255, 255, 255))
    else:
        bg = (30, 64, 175, 255)  # Clean royal blue
        ring = (191, 219, 254, 255)
        draw.ellipse((4, 4, 60, 60), fill=bg, outline=ring, width=3)
        # Crisp white microphone glyph
        draw.rounded_rectangle((25, 14, 39, 36), radius=7, fill=(255, 255, 255, 255))
        draw.arc((19, 22, 45, 44), start=0, end=180, fill=(255, 255, 255, 255), width=4)
        draw.line((32, 44, 32, 51), fill=(255, 255, 255, 255), width=4)
        draw.line((24, 51, 40, 51), fill=(255, 255, 255, 255), width=4)

    return img


class CaptureKeys(threading.Thread):
    """Register capture commands only for the duration of screen recording."""

    def __init__(self, callback: Any):
        super().__init__(daemon=True)
        self.callback = callback
        self.registered: dict[int, str] = {}
        self.stop_event = threading.Event()
        self.ready = threading.Event()

    def run(self) -> None:
        user = ctypes.windll.user32
        msg = wintypes.MSG()
        for key, kind in zip("SBAP", ("manual", "bookmark", "action", "pause")):
            if user.RegisterHotKey(None, ord(key), MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, ord(key)):
                self.registered[ord(key)] = kind
        self.ready.set()
        try:
            while not self.stop_event.wait(0.08):
                while user.PeekMessageW(ctypes.byref(msg), None, WM_HOTKEY, WM_HOTKEY, 1):
                    if msg.wParam in self.registered:
                        self.callback(self.registered[msg.wParam])
        finally:
            for key in self.registered:
                user.UnregisterHotKey(None, key)


class HotkeyListener(threading.Thread):
    """Native Win32 global hotkey thread (no admin rights required)."""

    def __init__(self, on_trigger: Any) -> None:
        super().__init__(daemon=True)
        self.on_trigger = on_trigger
        self.thread_id: int | None = None
        self.registered_label: str | None = None
        self.ready = threading.Event()

    def run(self) -> None:
        if sys.platform != "win32":
            self.ready.set()
            return
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        self.thread_id = kernel32.GetCurrentThreadId()

        for label, mods, vk in HOTKEY_CANDIDATES:
            if user32.RegisterHotKey(None, HOTKEY_ID, mods, vk):
                self.registered_label = label
                logging.info("Global hotkey %s registered.", label)
                break
            logging.info("Global hotkey %s unavailable; trying next candidate.", label)

        self.ready.set()
        if self.registered_label is None:
            logging.warning("No global hotkey could be registered; tray click still works.")
            return

        msg = wintypes.MSG()
        try:
            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) != 0:
                if msg.message == WM_HOTKEY and msg.wParam == HOTKEY_ID:
                    try:
                        self.on_trigger()
                    except Exception:
                        logging.exception("Error handling hotkey trigger")
        finally:
            user32.UnregisterHotKey(None, HOTKEY_ID)

    def stop(self) -> None:
        if sys.platform == "win32" and self.thread_id is not None:
            ctypes.windll.user32.PostThreadMessageW(self.thread_id, WM_QUIT, 0, 0)


def _pending_recordings() -> dict[Path, str]:
    pending = {}
    for path in sorted(DEFAULT_CONFIG.recordings_dir.glob("*_meta.json"), reverse=True):
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(meta, dict):
                continue
            if meta.get("transcript_retry"):
                action = "Retry missing transcript"
            elif meta.get("recording_pending"):
                action = "Recover recording"
            else:
                continue
            audio = (meta.get(k) for k in ("others_wav", "you_wav", "archived_mp3"))
            if any(p and Path(p).is_file() and Path(p).stat().st_size > 44 for p in audio):
                pending[path] = f"{action} — {path.name.removesuffix('_meta.json')}"
        except (OSError, ValueError, TypeError):
            logging.warning("Unable to inspect recording %s", path.name)
    return pending


class MeetingTrayApp:
    def __init__(self) -> None:
        self.state = "idle"
        self._quitting = False
        self._capture_warning = False
        self._pending = _pending_recordings()
        self._settings_path = DEFAULT_CONFIG.root_dir / "tray_settings.json"
        self.capture_area = CaptureArea()
        self._choosing_area = False
        self._capture_keys: CaptureKeys | None = None
        self.capture_mic = True
        self.capture_screen = True
        self.auto_sync_notion = True
        try:
            settings = json.loads(self._settings_path.read_text(encoding="utf-8"))
            for name in ("capture_mic", "capture_screen", "auto_sync_notion"):
                if isinstance(settings, dict) and isinstance(settings.get(name), bool):
                    setattr(self, name, settings[name])
            if isinstance(settings, dict):
                self.capture_area = CaptureArea.from_settings(settings.get("capture_area"))
        except FileNotFoundError:
            pass
        except (OSError, ValueError):
            self.capture_screen = False
            logging.warning("Could not load tray settings", exc_info=True)
        self.latest_note: Path | None = self._find_latest_note()
        self.latest_notion_url: str | None = self._extract_notion_url(self.latest_note)
        self._lock = threading.Lock()
        self._stop_event: threading.Event | None = None
        self._screen_monitor: Any = None
        self._record_started_at: float = 0.0
        self._ticker_stop = threading.Event()

        self._icons = {
            "idle": _make_icon_image("idle"),
            "starting": _make_icon_image("processing"),
            "recording": _make_icon_image("recording"),
            "processing": _make_icon_image("processing"),
        }

        self.hotkey = HotkeyListener(self.toggle_recording)
        self.icon = pystray.Icon(
            name="meeting_notetaker",
            icon=self._icons["idle"],
            title="Meeting Note-Taker — Click or Ctrl+Alt+M to Record",
            menu=self._build_menu(),
        )

    def _find_latest_note(self) -> Path | None:
        DEFAULT_CONFIG.ensure_dirs()
        notes = sorted(
            DEFAULT_CONFIG.notes_dir.glob("*.md"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        return notes[0] if notes else None

    def _find_latest_recording_meta(self) -> Path | None:
        DEFAULT_CONFIG.ensure_dirs()
        metas = sorted(
            DEFAULT_CONFIG.recordings_dir.glob("*_meta.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        return metas[0] if metas else None

    def _extract_notion_url(self, note_path: Path | None) -> str | None:
        if not note_path or not note_path.exists():
            return None
        try:
            for line in note_path.read_text(encoding="utf-8").splitlines()[:25]:
                if line.startswith("notion_url:"):
                    return line.split(":", 1)[1].strip() or None
        except Exception:
            pass
        return None

    def _hotkey_suffix(self) -> str:
        return f" ({self.hotkey.registered_label})" if self.hotkey.registered_label else ""

    def _idle_tooltip(self) -> str:
        hk = f" or {self.hotkey.registered_label}" if self.hotkey.registered_label else ""
        return f"Meeting Note-Taker — Click{hk} to Record"

    def _build_menu(self) -> pystray.Menu:
        def toggle_label(_item: Any) -> str:
            suffix = self._hotkey_suffix()
            if self.state == "starting":
                return "Cancel Recording Start"
            if self.state == "recording":
                return f"Stop Recording{suffix}"
            if self.state == "processing":
                return "Processing Notes..."
            return f"Start Recording{suffix}"

        return pystray.Menu(
            pystray.MenuItem(
                toggle_label,
                self._on_toggle_clicked,
                default=True,  # Left-click tray icon directly toggles recording
                enabled=lambda _item: self.state != "processing",
            ),
            self._capture_item("Snap Screenshot Now", "manual"),
            self._capture_item("Bookmark This View", "bookmark"),
            self._capture_item("Flag Action With Screenshot", "action"),
            self._capture_item("Pause Screenshots", "pause"),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                "Open Latest Note",
                self._on_open_latest_note,
                enabled=lambda _item: self._find_latest_note() is not None,
            ),
            pystray.MenuItem(
                "Open Latest Notion Page",
                self._on_open_latest_notion,
                enabled=lambda _item: bool(
                    self.latest_notion_url or self._extract_notion_url(self._find_latest_note())
                ),
            ),
            pystray.MenuItem(
                "Sync Latest Note to Notion",
                self._on_sync_latest_to_notion,
                enabled=lambda _item: self.state == "idle"
                and self._find_latest_note() is not None
                and bool(DEFAULT_CONFIG.get_notion_api_key()),
            ),
            pystray.MenuItem(
                "Re-process Latest Recording",
                self._on_reprocess_latest_recording,
                enabled=lambda _item: self.state == "idle"
                and self._find_latest_recording_meta() is not None,
            ),
            pystray.MenuItem(
                "Unfinished Meetings",
                pystray.Menu(self._recovery_items),
                visible=lambda _item: bool(self._pending),
                enabled=lambda _item: self.state == "idle",
            ),
            pystray.MenuItem("Open Notes Folder", self._on_open_notes_folder),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                "Auto-Sync to Notion",
                self._on_toggle_notion_sync,
                checked=lambda _item: self.auto_sync_notion,
            ),
            pystray.MenuItem(
                "Capture Screen Slides",
                self._on_toggle_screen,
                checked=lambda _item: self.capture_screen,
                enabled=lambda _item: self.state == "idle",
            ),
            pystray.MenuItem(
                "Capture Area",
                pystray.Menu(self._area_items),
                enabled=lambda _: self.state == "idle",
            ),
            pystray.MenuItem(
                "Record Mic + Meeting",
                self._on_toggle_mic,
                checked=lambda _item: self.capture_mic,
                enabled=lambda _item: self.state == "idle",
            ),
            pystray.MenuItem(
                "Start with Windows",
                self._on_toggle_autostart,
                checked=lambda _item: _is_autostart_enabled(),
            ),
            pystray.MenuItem("Configure API Keys (.env)", self._on_open_env_file),
            pystray.MenuItem("Open Log File", self._on_open_log),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Quit", self._on_quit),
        )

    def _area_items(self) -> list[pystray.MenuItem]:
        def option(title: str, device: str, select: bool = False) -> pystray.MenuItem:
            def activate() -> None:
                if self.state != "idle":
                    return
                self._choosing_area = True
                try:
                    region = choose_region(monitors()[device]) if select else None
                    if select and region is None:
                        return
                    self.capture_area = CaptureArea(device, region)
                    self._save_settings()
                except Exception as exc:
                    self._notify("Capture Area Unavailable", str(exc))
                finally:
                    self._choosing_area = False

            return pystray.MenuItem(
                title, activate,
                checked=lambda _: self.capture_area.device == device and bool(self.capture_area.region) == select,
                radio=True,
            )

        items = [option("Primary monitor", "")]
        for number, (device, (x, y, right, bottom)) in enumerate(monitors().items(), 1):
            label = f"Display {number} ({right - x} × {bottom - y})"
            items.append(option(label, device))
            items.append(option(f"Select region on display {number}…", device, True))
        return items

    def _capture_item(self, label: str, kind: str) -> pystray.MenuItem:
        def title(_item: Any) -> str:
            mon = self._screen_monitor
            caption = "Resume Screenshots" if kind == "pause" and mon and mon.paused else label
            if self._capture_keys:
                for key, action in self._capture_keys.registered.items():
                    if kind == action:
                        return f"{caption} (Ctrl+Alt+{chr(key)})"
            return caption

        return pystray.MenuItem(
            title, lambda: self._capture_command(kind),
            enabled=lambda _: self.state == "recording" and self._screen_monitor is not None
            and (kind == "pause" or not self._screen_monitor.paused),
        )

    def _recovery_items(self) -> list[pystray.MenuItem]:
        def item(path: Path, label: str) -> pystray.MenuItem:
            def recover() -> None:
                self._reprocess(path)

            return pystray.MenuItem(label, recover)

        return [item(path, label) for path, label in self._pending.items()]

    def _notify(self, title: str, message: str) -> None:
        try:
            self.icon.notify(message, title)
        except Exception:
            logging.debug("Tray notification skipped", exc_info=True)

    def _set_state(self, new_state: str, tooltip: str) -> None:
        self.state = new_state
        self.icon.icon = self._icons[new_state]
        self.icon.title = tooltip
        try:
            self.icon.update_menu()
        except Exception:
            pass

    def _tooltip_ticker(self) -> None:
        while not self._ticker_stop.wait(1.0):
            if self.state == "recording":
                elapsed = int(max(0.0, time.monotonic() - self._record_started_at))
                m, s = divmod(elapsed, 60)
                h, m = divmod(m, 60)
                stamp = f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"
                hk = f" or {self.hotkey.registered_label}" if self.hotkey.registered_label else ""
                status = "Audio warning" if self._capture_warning else "Recording"
                self.icon.title = f"{status} [{stamp}] — Click{hk} to stop"

    def toggle_recording(self) -> None:
        with self._lock:
            if self._quitting or self._choosing_area:
                return
            if self.state == "idle":
                self._start_recording_locked()
            elif self.state in ("starting", "recording"):
                self._stop_recording_locked()
            else:
                self._notify("Meeting Note-Taker", "Still finishing previous meeting notes...")

    def _start_recording_locked(self) -> None:
        self._stop_event = threading.Event()
        self._capture_warning = False
        platform = _detect_active_platform()
        self._set_state("starting", "Opening audio devices...")
        logging.info(
            "Starting recording (platform=%s, mic=%s, screen=%s)",
            platform,
            self.capture_mic,
            self.capture_screen,
        )

        worker = threading.Thread(
            target=self._record_and_process_worker,
            args=(platform, self._stop_event, self.capture_mic, self.capture_screen),
            daemon=False,
        )
        worker.start()

    def _stop_recording_locked(self) -> None:
        if self._stop_event is not None:
            logging.info("Stop requested by user.")
            self._stop_event.set()
            self._set_state("processing", "Saving recording...")

    def _recording_ready(self) -> None:
        with self._lock:
            if self.state != "starting" or self._quitting:
                return
            self._record_started_at = time.monotonic()
            self._set_state("recording", "Recording — Click to stop")
            self._notify("Recording Started", "Click the tray icon when done.")

    def _audio_warning(self, message: str) -> None:
        self._capture_warning = True
        self._notify("Recording Audio Warning", message)

    def _finish_work(self) -> None:
        self._set_screen_monitor(None)
        with self._lock:
            self._stop_event = None
            self._screen_monitor = None
            if self._quitting:
                self.icon.stop()
            else:
                self._pending = _pending_recordings()
                self._set_state("idle", self._idle_tooltip())

    def _set_screen_monitor(self, monitor: Any) -> None:
        with self._lock:
            if self._capture_keys:
                self._capture_keys.stop_event.set()
                self._capture_keys = None
            self._screen_monitor = monitor
            if monitor is not None and sys.platform == "win32":
                self._capture_keys = CaptureKeys(self._capture_command)
                self._capture_keys.start()
                self._capture_keys.ready.wait(timeout=1.0)
            try:
                self.icon.update_menu()
            except Exception:
                pass

    def _record_and_process_worker(
        self,
        platform: str,
        stop_event: threading.Event,
        capture_mic: bool,
        capture_screen: bool,
    ) -> None:
        try:
            session = record_meeting(
                title="Meeting",
                platform=platform,
                capture_mic=capture_mic,
                capture_screen=capture_screen,
                on_screen_monitor=self._set_screen_monitor,
                capture_area=self.capture_area,
                on_screen_warning=self._screen_warning,
                stop_event=stop_event,
                config=DEFAULT_CONFIG,
                show_meter=False,
                track_pending=True,
                on_ready=self._recording_ready,
                on_warning=self._audio_warning,
            )
            with self._lock:
                if self._quitting:
                    return
                msg = (
                    "Analyzing voices + screenshots with Gemini AI..."
                    if DEFAULT_CONFIG.get_gemini_api_key()
                    else "Transcribing locally on RTX 4050..."
                )
                self._set_state("processing", msg)

            self._process_meeting(session.meta_path)
        except Exception as exc:
            logging.exception("Recording/processing pipeline failed")
            self._notify("Note-Taker Error", f"{type(exc).__name__}: {exc}")
        finally:
            self._finish_work()

    def _process_meeting(self, meta_path: Path) -> None:
        note_path = process_recording_session(meta_path, config=DEFAULT_CONFIG)
        self.latest_notion_url = self._extract_notion_url(note_path)
        self.latest_note = note_path
        logging.info("Notes generated: %s", note_path)

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("transcript_retry"):
            self._notify("Partial Transcript Saved", "Retry missing intervals under Unfinished Meetings.")
            return

        if self.auto_sync_notion and DEFAULT_CONFIG.get_notion_api_key():
            with self._lock:
                self._set_state("processing", "Syncing note & screenshots to Notion...")
            try:
                sync_res = sync_markdown_note_to_notion(note_path, config=DEFAULT_CONFIG)
                self.latest_notion_url = sync_res.url
                logging.info("Synced to Notion: %s", sync_res.url)
                self._notify(
                    "Notes Ready & Synced to Notion",
                    f"{note_path.stem} ({sync_res.uploaded_images} screenshot(s))",
                )
            except Exception as sync_exc:
                logging.warning("Notion auto-sync failed: %s", sync_exc)
                self._notify(
                    "Notes Saved Locally (Notion Sync Failed)",
                    f"{note_path.name} — {sync_exc}",
                )
        else:
            self._notify("Meeting Notes Ready", f"Saved: {note_path.name}")

    def _on_toggle_clicked(self, _icon: Any, _item: Any) -> None:
        self.toggle_recording()

    def _screen_warning(self, message: str) -> None:
        self._notify("Screenshots Paused", message)
        self.icon.update_menu()

    def _capture_command(self, kind: str) -> None:
        mon = self._screen_monitor
        if self.state != "recording" or mon is None:
            return
        if kind == "pause":
            mon.set_paused(not mon.paused)
            self.icon.update_menu()
            self._notify("Screenshots Paused" if mon.paused else "Screenshots Resumed", "Audio continues.")
            return
        cap = mon.capture_now(force=True, kind=kind)
        if cap:
            self._notify("Screenshot Saved", f"{kind.title()} at {cap.timestamp_label}")
        elif not mon.paused:
            self._notify("Capture Skipped", "Check the active window.")

    def _on_open_latest_note(self, _icon: Any, _item: Any) -> None:
        note = self._find_latest_note()
        if note and note.exists():
            os.startfile(str(note))

    def _on_open_latest_notion(self, _icon: Any, _item: Any) -> None:
        url = self.latest_notion_url or self._extract_notion_url(self._find_latest_note())
        if url:
            webbrowser.open(url)

    def _on_sync_latest_to_notion(self, _icon: Any, _item: Any) -> None:
        note = self._find_latest_note()
        if not note:
            return

        def _worker() -> None:
            with self._lock:
                if self.state != "idle":
                    return
                self._set_state("processing", "Syncing latest note to Notion...")
            try:
                sync_res = sync_markdown_note_to_notion(note, config=DEFAULT_CONFIG)
                self.latest_notion_url = sync_res.url
                self._notify(
                    "Synced to Notion",
                    f"{note.stem} ({sync_res.uploaded_images} screenshot(s))",
                )
            except Exception as exc:
                logging.exception("Manual Notion sync failed")
                self._notify("Notion Sync Error", str(exc))
            finally:
                self._finish_work()

        threading.Thread(target=_worker, daemon=True).start()

    def _on_reprocess_latest_recording(self, _icon: Any, _item: Any) -> None:
        meta_path = self._find_latest_recording_meta()
        if meta_path:
            self._reprocess(meta_path)

    def _reprocess(self, meta_path: Path) -> None:
        with self._lock:
            if self.state != "idle" or self._quitting:
                return
            self._set_state("processing", "Processing saved meeting...")

        def worker() -> None:
            try:
                self._process_meeting(meta_path)
            except Exception as exc:
                logging.exception("Processing saved meeting failed")
                self._notify("Re-process Error", str(exc))
            finally:
                self._finish_work()

        threading.Thread(target=worker, daemon=False).start()

    def _save_settings(self) -> None:
        try:
            write_json_atomic(self._settings_path, {
                "capture_area": {"device": self.capture_area.device, "region": self.capture_area.region},
                "capture_screen": self.capture_screen,
                "capture_mic": self.capture_mic,
                "auto_sync_notion": self.auto_sync_notion,
            })
        except OSError:
            logging.exception("Could not save tray settings")
            self._notify("Settings Could Not Be Saved", "Your change applies until you quit.")

    def _on_toggle_notion_sync(self, _icon: Any, _item: Any) -> None:
        self.auto_sync_notion = not self.auto_sync_notion
        self._save_settings()
        logging.info("Auto-sync to Notion toggled: %s", self.auto_sync_notion)

    def _on_open_notes_folder(self, _icon: Any, _item: Any) -> None:
        DEFAULT_CONFIG.ensure_dirs()
        os.startfile(str(DEFAULT_CONFIG.notes_dir))

    def _on_open_env_file(self, _icon: Any, _item: Any) -> None:
        env_path = DEFAULT_CONFIG.env_file
        if not env_path.exists():
            example_path = DEFAULT_CONFIG.root_dir / ".env.example"
            if example_path.exists():
                env_path.write_text(example_path.read_text(encoding="utf-8"), encoding="utf-8")
            else:
                env_path.write_text(
                    "GEMINI_API_KEY=PASTE_YOUR_GEMINI_API_KEY_HERE\n"
                    "MEETING_GEMINI_MODEL=gemini-3.5-flash\n"
                    "NOTION_API_KEY=PASTE_YOUR_NOTION_INTEGRATION_TOKEN_HERE\n"
                    "NOTION_DATABASE_ID=\n",
                    encoding="utf-8",
                )
        subprocess.Popen(["notepad.exe", str(env_path)])

    def _on_open_log(self, _icon: Any, _item: Any) -> None:
        log_path = DEFAULT_CONFIG.logs_dir / "tray.log"
        if log_path.exists():
            os.startfile(str(log_path))

    def _on_toggle_screen(self, _icon: Any, _item: Any) -> None:
        self.capture_screen = not self.capture_screen
        self._save_settings()
        logging.info("Capture screen slides toggled: %s", self.capture_screen)

    def _on_toggle_mic(self, _icon: Any, _item: Any) -> None:
        self.capture_mic = not self.capture_mic
        self._save_settings()
        logging.info("Capture mic toggled: %s", self.capture_mic)

    def _on_toggle_autostart(self, _icon: Any, _item: Any) -> None:
        try:
            enabled = _toggle_autostart()
            logging.info("Start with Windows toggled: %s", enabled)
            self._notify(
                "Meeting Note-Taker",
                "Auto-start with Windows enabled." if enabled else "Auto-start with Windows disabled.",
            )
        except Exception as exc:
            logging.exception("Failed to toggle startup shortcut")
            self._notify("Note-Taker Error", f"Could not update startup shortcut: {exc}")

    def _on_quit(self, _icon: Any, _item: Any) -> None:
        with self._lock:
            self._quitting = True
            self._ticker_stop.set()
            self.hotkey.stop()
            if self.state == "idle":
                self.icon.stop()
            elif self.state in ("starting", "recording"):
                self._stop_recording_locked()
            else:
                self.icon.title = "Finishing current task before exiting..."

    def _show_icon(self, icon: pystray.Icon) -> None:
        icon.visible = True
        if self._pending:
            self._notify(
                "Unfinished Meetings",
                f"{len(self._pending)} recording(s) available. Right-click to resume.",
            )

    def run(self) -> None:
        self.hotkey.start()
        self.hotkey.ready.wait(timeout=2.0)
        self.icon.title = self._idle_tooltip()
        ticker = threading.Thread(target=self._tooltip_ticker, daemon=True)
        ticker.start()
        logging.info("Meeting Note-Taker tray app started (hotkey=%s).", self.hotkey.registered_label)
        self.icon.run(setup=self._show_icon)


def main() -> int:
    enable_dpi_awareness()
    _setup_logging()
    mutex = _acquire_single_instance_mutex()
    if mutex is None:
        logging.info("Another instance is already running; exiting.")
        return 0
    app = MeetingTrayApp()
    app.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
