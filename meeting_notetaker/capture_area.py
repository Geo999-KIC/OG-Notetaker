"""Windows monitor selection in physical desktop coordinates."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import sys


Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class CaptureArea:
    device: str = ""
    region: Box | None = None  # Relative to the selected display.

    @classmethod
    def from_settings(cls, value: object) -> CaptureArea:
        if not isinstance(value, dict):
            return cls()
        device = value.get("device", "")
        region = value.get("region")
        if not isinstance(device, str):
            raise ValueError("Invalid monitor")
        if region is None:
            return cls(device)
        if not isinstance(region, list) or len(region) != 4 or not all(type(n) is int for n in region):
            raise ValueError("Invalid capture region")
        return cls(device, tuple(region))

    def bounds(self, displays: dict[str, Box]) -> Box:
        device = self.device or next(iter(displays), "")
        if device not in displays:
            raise ValueError("Selected monitor unavailable")
        x, y, right, bottom = displays[device]
        if self.region is None:
            return displays[device]
        left, top, r, b = self.region
        if not (0 <= left < r <= right - x and 0 <= top < b <= bottom - y):
            raise ValueError("Selected region no longer fits the display")
        return x + left, y + top, x + r, y + b


def enable_dpi_awareness() -> None:
    if sys.platform == "win32":
        try:
            ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        except AttributeError:
            ctypes.windll.user32.SetProcessDPIAware()


def monitors() -> dict[str, Box]:
    """Primary first. Negative desktop origins are valid on Windows."""
    if sys.platform != "win32":
        return {}

    class MonitorInfo(ctypes.Structure):
        _fields_ = [
            ("size", wintypes.DWORD), ("bounds", wintypes.RECT), ("work", wintypes.RECT),
            ("flags", wintypes.DWORD), ("device", wintypes.WCHAR * 32),
        ]

    found = {}
    user = ctypes.windll.user32

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HANDLE, wintypes.HDC,
                        ctypes.POINTER(wintypes.RECT), wintypes.LPARAM)
    def collect(handle, dc, rect, data):
        info = MonitorInfo()
        info.size = ctypes.sizeof(info)
        if user.GetMonitorInfoW(wintypes.HANDLE(handle), ctypes.byref(info)):
            b = info.bounds
            found[info.device] = (b.left, b.top, b.right, b.bottom)
        return True

    user.EnumDisplayMonitors(None, None, collect, 0)
    return dict(sorted(found.items(), key=lambda pair: pair[1][:2] != (0, 0)))


def choose_region(display: Box) -> Box | None:
    """Drag a rectangle on a transparent overlay. Escape cancels."""
    import tkinter as tk

    x, y, right, bottom = display
    root = tk.Tk()
    root.withdraw()
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    root.attributes("-alpha", 0.36)
    root.geometry(f"{right-x}x{bottom-y}+0+0")
    canvas = tk.Canvas(root, bg="black", cursor="crosshair", highlightthickness=0)
    canvas.pack(fill="both", expand=True)
    canvas.create_text(24, 24, anchor="nw", fill="white", font=("Segoe UI", 16),
                       text="Drag to select the presentation area   ·   Esc to cancel")
    outline = canvas.create_rectangle(0, 0, 0, 0, outline="white", width=4, fill="#2285ee")
    start = None
    selection = None

    def begin(event):
        nonlocal start
        start = event.x, event.y

    def drag(event):
        if start:
            canvas.coords(outline, *start, event.x, event.y)

    def finish(event):
        nonlocal selection
        if start:
            left, r = sorted((start[0], min(max(event.x, 0), right - x)))
            top, b = sorted((start[1], min(max(event.y, 0), bottom - y)))
            if r - left >= 64 and b - top >= 64:
                selection = (left, top, r, b)
                root.quit()

    canvas.bind("<Button-1>", begin)
    canvas.bind("<B1-Motion>", drag)
    canvas.bind("<ButtonRelease-1>", finish)
    root.bind("<Escape>", lambda _: root.quit())
    try:
        root.deiconify()
        root.update_idletasks()
        user = ctypes.windll.user32
        user.GetAncestor.restype = wintypes.HWND
        hwnd = user.GetAncestor(wintypes.HWND(root.winfo_id()), 2)
        if not hwnd or not user.SetWindowPos(wintypes.HWND(hwnd), -1, x, y, right-x, bottom-y, 0):
            raise OSError("Could not position the region selector")
        root.focus_force()
        root.mainloop()
        return selection
    finally:
        root.destroy()
