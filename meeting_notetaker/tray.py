r"""Windows System Tray application for 1-click & global hotkey meeting recording.

Launch silently with pythonw.exe (no PowerShell/console window):
  .venv\Scripts\pythonw.exe -m meeting_notetaker.tray
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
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

from .config import DEFAULT_CONFIG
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


class MeetingTrayApp:
    def __init__(self) -> None:
        self.state = "idle"  # idle | recording | processing
        self.capture_mic = True
        self.capture_screen = True
        self.auto_sync_notion = True
        self.latest_note: Path | None = self._find_latest_note()
        self.latest_notion_url: str | None = self._extract_notion_url(self.latest_note)
        self._lock = threading.Lock()
        self._stop_event: threading.Event | None = None
        self._screen_monitor: Any = None
        self._record_started_at: float = 0.0
        self._ticker_stop = threading.Event()

        self._icons = {
            "idle": _make_icon_image("idle"),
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
            pystray.MenuItem(
                "Snap Screenshot Now",
                self._on_snap_screenshot,
                enabled=lambda _item: self.state == "recording" and self._screen_monitor is not None,
            ),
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
                self.icon.title = f"Recording [{stamp}] — Click{hk} to stop"

    def toggle_recording(self) -> None:
        with self._lock:
            if self.state == "idle":
                self._start_recording_locked()
            elif self.state == "recording":
                self._stop_recording_locked()
            else:
                self._notify("Meeting Note-Taker", "Still finishing previous meeting notes...")

    def _start_recording_locked(self) -> None:
        self._stop_event = threading.Event()
        self._record_started_at = time.monotonic()
        platform = _detect_active_platform()
        hk = f" or {self.hotkey.registered_label}" if self.hotkey.registered_label else ""
        self._set_state("recording", f"Recording [00:00] — Click{hk} to stop")
        logging.info(
            "Starting recording (platform=%s, mic=%s, screen=%s)",
            platform,
            self.capture_mic,
            self.capture_screen,
        )
        self._notify("Recording Started", f"Click tray icon{hk} when done.")

        worker = threading.Thread(
            target=self._record_and_process_worker,
            args=(platform, self._stop_event, self.capture_mic, self.capture_screen),
            daemon=True,
        )
        worker.start()

    def _stop_recording_locked(self) -> None:
        if self._stop_event is not None:
            logging.info("Stop requested by user.")
            self._stop_event.set()
            msg = (
                "Processing audio + slides with Gemini AI..."
                if DEFAULT_CONFIG.get_gemini_api_key()
                else "Transcribing locally on RTX 4050..."
            )
            self._set_state("processing", msg)

    def _set_screen_monitor(self, monitor: Any) -> None:
        with self._lock:
            self._screen_monitor = monitor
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
                stop_event=stop_event,
                config=DEFAULT_CONFIG,
                show_meter=False,
            )
            with self._lock:
                msg = (
                    "Analyzing voices + screenshots with Gemini AI..."
                    if DEFAULT_CONFIG.get_gemini_api_key()
                    else "Transcribing locally on RTX 4050..."
                )
                self._set_state("processing", msg)

            note_path = process_recording_session(
                session.meta_path,
                use_gemini=True,
                use_ollama=True,
                auto_title=True,
                config=DEFAULT_CONFIG,
            )
            self.latest_note = note_path
            logging.info("Notes generated: %s", note_path)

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
        except Exception as exc:
            logging.exception("Recording/processing pipeline failed")
            self._notify("Note-Taker Error", f"{type(exc).__name__}: {exc}")
        finally:
            with self._lock:
                self._stop_event = None
                self._screen_monitor = None
                self._set_state("idle", self._idle_tooltip())

    def _on_toggle_clicked(self, _icon: Any, _item: Any) -> None:
        self.toggle_recording()

    def _on_snap_screenshot(self, _icon: Any, _item: Any) -> None:
        mon = self._screen_monitor
        if mon is not None:
            cap = mon.capture_now(force=True)
            if cap is not None:
                logging.info("Manual screenshot snapped: %s", cap.filename)
                self._notify("Screenshot Saved", f"Captured slide at {cap.timestamp_label}")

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
                with self._lock:
                    self._set_state("idle", self._idle_tooltip())

        threading.Thread(target=_worker, daemon=True).start()

    def _on_reprocess_latest_recording(self, _icon: Any, _item: Any) -> None:
        meta_path = self._find_latest_recording_meta()
        if not meta_path:
            return

        def _worker() -> None:
            with self._lock:
                if self.state != "idle":
                    return
                self._set_state("processing", "Re-processing latest recording with Gemini...")
            try:
                note_path = process_recording_session(
                    meta_path,
                    use_gemini=True,
                    use_ollama=True,
                    auto_title=True,
                    archive_audio=True,
                    config=DEFAULT_CONFIG,
                )
                self.latest_note = note_path
                if self.auto_sync_notion and DEFAULT_CONFIG.get_notion_api_key():
                    with self._lock:
                        self._set_state("processing", "Syncing note & screenshots to Notion...")
                    sync_res = sync_markdown_note_to_notion(note_path, config=DEFAULT_CONFIG)
                    self.latest_notion_url = sync_res.url
                    self._notify(
                        "Re-processed & Synced to Notion",
                        f"{note_path.stem} ({sync_res.uploaded_images} screenshot(s))",
                    )
                else:
                    self._notify("Re-processing Complete", f"Saved: {note_path.name}")
            except Exception as exc:
                logging.exception("Re-processing latest recording failed")
                self._notify("Re-process Error", str(exc))
            finally:
                with self._lock:
                    self._set_state("idle", self._idle_tooltip())

        threading.Thread(target=_worker, daemon=True).start()

    def _on_toggle_notion_sync(self, _icon: Any, _item: Any) -> None:
        self.auto_sync_notion = not self.auto_sync_notion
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
        logging.info("Capture screen slides toggled: %s", self.capture_screen)

    def _on_toggle_mic(self, _icon: Any, _item: Any) -> None:
        self.capture_mic = not self.capture_mic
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
        if self._stop_event is not None:
            self._stop_event.set()
        self._ticker_stop.set()
        self.hotkey.stop()
        self.icon.stop()

    def run(self) -> None:
        self.hotkey.start()
        self.hotkey.ready.wait(timeout=2.0)
        self.icon.title = self._idle_tooltip()
        ticker = threading.Thread(target=self._tooltip_ticker, daemon=True)
        ticker.start()
        logging.info("Meeting Note-Taker tray app started (hotkey=%s).", self.hotkey.registered_label)
        self.icon.run()


def main() -> int:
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
