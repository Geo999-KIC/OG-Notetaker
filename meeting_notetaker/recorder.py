"""Wall-clock-synchronized dual-channel Windows WASAPI recorder.

Captures system loopback audio (other meeting participants) and your microphone
(you) into separate 16 kHz mono WAV tracks using a lock-free async queue writer
so PortAudio's real-time audio callback never blocks on NumPy or disk I/O.
"""

from __future__ import annotations

import json
import logging
import queue
import re
import sys
import threading
import time
import wave
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

if sys.platform == "win32":
    import msvcrt
else:
    msvcrt = None  # type: ignore[assignment]

import numpy as np

from .audio_devices import resolve_capture_devices
from .config import AppConfig, DEFAULT_CONFIG, write_json_atomic
from .screen_capture import ScreenCaptureMonitor
from .capture_area import CaptureArea


@dataclass
class RecordingSession:
    session_id: str
    title: str
    platform: str
    started_at: str
    ended_at: str
    duration_seconds: float
    others_wav: Path
    you_wav: Path | None
    meta_path: Path
    loopback_device: str
    mic_device: str | None
    screenshots_dir: Path | None = None
    screenshots: list[dict[str, Any]] | None = None


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower()).strip("-")
    return slug[:60] or "meeting"


def _downsample_to_mono_int16(
    raw_bytes: bytes,
    channels: int,
    src_rate: int,
    dst_rate: int,
) -> np.ndarray:
    """Convert interleaved int16 PCM bytes to mono int16 at dst_rate."""
    samples = np.frombuffer(raw_bytes, dtype=np.int16)
    if samples.size == 0:
        return np.empty(0, dtype=np.int16)

    if channels > 1:
        usable = (samples.size // channels) * channels
        samples = samples[:usable].reshape(-1, channels).astype(np.float32).mean(axis=1)
    else:
        samples = samples.astype(np.float32)

    if src_rate == dst_rate:
        return np.clip(samples, -32768, 32767).astype(np.int16)

    # Exact integer decimation (e.g. 48000 -> 16000) with box-average anti-aliasing
    if src_rate % dst_rate == 0:
        factor = src_rate // dst_rate
        usable = (samples.size // factor) * factor
        if usable == 0:
            return np.empty(0, dtype=np.int16)
        decimated = samples[:usable].reshape(-1, factor).mean(axis=1)
        return np.clip(decimated, -32768, 32767).astype(np.int16)

    # General resampling (e.g. 44100 -> 16000)
    dst_len = max(1, int(round(samples.size * dst_rate / src_rate)))
    x_old = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
    resampled = np.interp(x_new, x_old, samples)
    return np.clip(resampled, -32768, 32767).astype(np.int16)


class _AlignedTrackWriter:
    """Non-blocking async WAV writer that pads silence to keep wall-clock alignment."""

    def __init__(
        self,
        wav_path: Path,
        src_rate: int,
        src_channels: int,
        dst_rate: int,
        start_monotonic: float,
        drift_pad_seconds: float = 0.20,
        max_queue_chunks: int = 400,
    ) -> None:
        self.wav_path = wav_path
        self.src_rate = src_rate
        self.src_channels = src_channels
        self.dst_rate = dst_rate
        self.start_monotonic = start_monotonic
        self.drift_pad_samples = int(drift_pad_seconds * dst_rate)

        self._wf = wave.open(str(wav_path), "wb")
        self._wf.setnchannels(1)
        self._wf.setsampwidth(2)  # 16-bit PCM
        self._wf.setframerate(dst_rate)

        self.written_samples = 0
        self.current_level = 0.0
        self.dropped_chunks = 0
        self.write_failed = False
        self._closed = False

        self._queue: queue.Queue[tuple[float, bytes] | None] = queue.Queue(
            maxsize=max_queue_chunks
        )
        self._worker = threading.Thread(target=self._writer_loop, daemon=True)
        self._worker.start()

    def enqueue_chunk(self, raw_bytes: bytes) -> None:
        """Fast non-blocking enqueue safe to call inside PortAudio's audio callback."""
        if self._closed or not raw_bytes:
            return
        try:
            self._queue.put_nowait((time.monotonic(), raw_bytes))
        except queue.Full:
            self.dropped_chunks += 1

    def write_chunk(self, raw_bytes: bytes) -> None:
        """Alias for enqueue_chunk."""
        self.enqueue_chunk(raw_bytes)

    def _process_chunk(self, captured_at: float, raw_bytes: bytes) -> None:
        mono = _downsample_to_mono_int16(
            raw_bytes, self.src_channels, self.src_rate, self.dst_rate
        )
        if mono.size == 0:
            return

        rms = float(np.sqrt(np.mean(mono.astype(np.float32) ** 2))) / 32768.0
        self.current_level = min(1.0, rms * 6.0)

        elapsed = max(0.0, captured_at - self.start_monotonic)
        expected_end = int(elapsed * self.dst_rate)
        expected_start = max(0, expected_end - mono.size)

        gap = expected_start - self.written_samples
        if gap > self.drift_pad_samples:
            silence = np.zeros(gap, dtype=np.int16)
            self._wf.writeframes(silence.tobytes())
            self.written_samples += gap

        self._wf.writeframes(mono.tobytes())
        self.written_samples += mono.size

    def _writer_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                break
            try:
                self._process_chunk(item[0], item[1])
            except Exception:
                if not self.write_failed:
                    logging.exception("Audio chunk write error on %s", self.wav_path.name)
                    self.write_failed = True

    def _pad_to_now_unlocked(self) -> None:
        elapsed = max(0.0, time.monotonic() - self.start_monotonic)
        expected = int(elapsed * self.dst_rate)
        gap = expected - self.written_samples
        if gap > 0:
            silence = np.zeros(gap, dtype=np.int16)
            self._wf.writeframes(silence.tobytes())
            self.written_samples += gap

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._queue.put(None)
        self._worker.join()
        try:
            self._pad_to_now_unlocked()
        finally:
            self._wf.close()
        if self.dropped_chunks:
            logging.warning(
                "Dropped %d audio buffer(s) on %s under heavy system load.",
                self.dropped_chunks,
                self.wav_path.name,
            )


def _level_bar(level: float, width: int = 8) -> str:
    filled = int(round(min(1.0, max(0.0, level)) * width))
    return "#" * filled + "-" * (width - filled)


def _format_hms(seconds: float) -> str:
    total = int(seconds)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def recover_recording(meta_path: Path) -> None:
    """Rebuild missing stop-time metadata from the tracks left after interruption."""
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not meta.get("recording_pending") or meta.get("ended_at"):
        return

    duration = 0.0
    for key in ("others_wav", "you_wav"):
        if not meta.get(key):
            continue
        path = Path(meta[key])
        try:
            with wave.open(str(path), "rb") as track:
                frames = track.getnframes()
                rate = track.getframerate()
        except (OSError, wave.Error, EOFError):
            frames = 0
        if not frames:
            meta[key] = None
        else:
            duration = max(duration, frames / rate)
    if not duration:
        raise ValueError("No readable audio has been saved for this meeting.")

    started = datetime.fromisoformat(meta["started_at"])
    meta["duration_seconds"] = round(duration, 2)
    meta["ended_at"] = (started + timedelta(seconds=duration)).isoformat()
    meta["interrupted"] = True
    shots = []
    if meta.get("screenshots_dir"):
        for path in Path(meta["screenshots_dir"]).glob("*.jpg"):
            match = re.fullmatch(r"(?:(\d+)h)?(\d+)m(\d+)s(?:_(manual|bookmark|action))?(?:_\d+)?", path.stem)
            if match:
                h, m, s = (int(v or 0) for v in match.groups()[:3])
                elapsed = h * 3600 + m * 60 + s
                shots.append({
                    "timestamp_seconds": elapsed,
                    "timestamp_label": _format_hms(elapsed),
                    "filename": path.name,
                    "path": str(path),
                    "window_title": "",
                    "kind": match.group(4) or "auto",
                })
    meta["screenshots"] = sorted(shots, key=lambda shot: shot["timestamp_seconds"])
    write_json_atomic(meta_path, meta)


def record_meeting(
    title: str = "Meeting",
    platform: str = "unknown",
    duration_seconds: float | None = None,
    loopback_index: int | None = None,
    mic_index: int | None = None,
    capture_mic: bool = True,
    capture_screen: bool = True,
    on_screen_monitor: Any = None,
    stop_event: threading.Event | None = None,
    config: AppConfig = DEFAULT_CONFIG,
    show_meter: bool = True,
    on_ready: Callable[[], None] | None = None,
    on_warning: Callable[[str], None] | None = None,
    track_pending: bool = False,
    capture_area: CaptureArea = CaptureArea(),
    on_screen_warning: Callable[[str], None] | None = None,
) -> RecordingSession:
    """Record system loopback + optional microphone + change-detected screenshots."""
    import pyaudiowpatch as pyaudio

    config.ensure_dirs()
    started_dt = datetime.now().astimezone()
    timestamp = started_dt.strftime("%Y-%m-%d_%H-%M-%S")
    session_id = f"{timestamp}_{_slugify(title)}"

    others_wav = config.recordings_dir / f"{session_id}_others.wav"
    you_wav = config.recordings_dir / f"{session_id}_you.wav" if capture_mic else None
    meta_path = config.recordings_dir / f"{session_id}_meta.json"
    screenshots_dir = (config.screenshots_dir / session_id) if capture_screen else None
    screen_monitor: ScreenCaptureMonitor | None = None
    captured_screenshots: list[dict[str, Any]] = []

    with pyaudio.PyAudio() as pa, ExitStack() as cleanup:
        lb_info, mic_info = resolve_capture_devices(
            pa,
            loopback_index=loopback_index,
            mic_index=mic_index,
            capture_mic=capture_mic,
        )

        if mic_info is None:
            you_wav = None

        lb_rate = int(lb_info["defaultSampleRate"])
        lb_channels = max(1, int(lb_info["maxInputChannels"]))

        if track_pending:
            write_json_atomic(meta_path, {
                "session_id": session_id,
                "title": title,
                "platform": platform,
                "started_at": started_dt.isoformat(),
                "others_wav": str(others_wav),
                "you_wav": str(you_wav) if you_wav else None,
                "loopback_device": str(lb_info["name"]),
                "mic_device": str(mic_info["name"]) if mic_info else None,
                "screenshots_dir": str(screenshots_dir) if screenshots_dir else None,
                "recording_pending": True,
            })

        start_monotonic = time.monotonic()
        others_writer = _AlignedTrackWriter(
            wav_path=others_wav,
            src_rate=lb_rate,
            src_channels=lb_channels,
            dst_rate=config.sample_rate,
            start_monotonic=start_monotonic,
        )

        cleanup.callback(others_writer.close)
        you_writer: _AlignedTrackWriter | None = None
        if mic_info is not None and you_wav is not None:
            mic_rate = int(mic_info["defaultSampleRate"])
            mic_channels = max(1, int(mic_info["maxInputChannels"]))
            you_writer = _AlignedTrackWriter(
                wav_path=you_wav,
                src_rate=mic_rate,
                src_channels=mic_channels,
                dst_rate=config.sample_rate,
                start_monotonic=start_monotonic,
            )

            cleanup.callback(you_writer.close)

        def _lb_callback(
            in_data: bytes,
            frame_count: int,
            time_info: dict[str, Any],
            status: int,
        ) -> tuple[None, int]:
            try:
                if in_data:
                    others_writer.enqueue_chunk(in_data)
            except Exception:
                pass
            return (None, pyaudio.paContinue)

        def _mic_callback(
            in_data: bytes,
            frame_count: int,
            time_info: dict[str, Any],
            status: int,
        ) -> tuple[None, int]:
            try:
                if in_data and you_writer is not None:
                    you_writer.enqueue_chunk(in_data)
            except Exception:
                pass
            return (None, pyaudio.paContinue)

        def close_stream(stream: Any) -> None:
            try:
                stream.stop_stream()
            except Exception:
                logging.debug("Stream already stopped", exc_info=True)
            try:
                stream.close()
            except Exception:
                logging.warning("Unable to close audio stream", exc_info=True)

        lb_stream = pa.open(
            format=pyaudio.paInt16,
            channels=lb_channels,
            rate=lb_rate,
            input=True,
            input_device_index=int(lb_info["index"]),
            frames_per_buffer=max(512, int(lb_rate * 0.05)),
            stream_callback=_lb_callback,
        )

        cleanup.callback(close_stream, lb_stream)
        mic_stream = None
        if mic_info is not None and you_writer is not None:
            mic_rate = int(mic_info["defaultSampleRate"])
            mic_channels = max(1, int(mic_info["maxInputChannels"]))
            mic_stream = pa.open(
                format=pyaudio.paInt16,
                channels=mic_channels,
                rate=mic_rate,
                input=True,
                input_device_index=int(mic_info["index"]),
                frames_per_buffer=max(512, int(mic_rate * 0.05)),
                stream_callback=_mic_callback,
            )

            cleanup.callback(close_stream, mic_stream)

        if capture_screen and screenshots_dir is not None:
            screen_monitor = ScreenCaptureMonitor(
                output_dir=screenshots_dir,
                area=capture_area,
                on_warning=on_screen_warning,
                start_monotonic=start_monotonic,
            )
            screen_monitor.start()
            cleanup.callback(screen_monitor.stop)
            if callable(on_screen_monitor):
                on_screen_monitor(screen_monitor)

        if on_ready:
            on_ready()

        def warn(message: str) -> None:
            logging.warning(message)
            if on_warning:
                on_warning(message)

        if capture_mic and mic_stream is None:
            warn("Microphone unavailable. Only meeting audio is being recorded.")

        print(f"Recording started: {title}")
        print(f"  Meeting audio (loopback): [{lb_info['index']}] {lb_info['name']}")
        if mic_info is not None:
            print(f"  Your microphone:          [{mic_info['index']}] {mic_info['name']}")
        else:
            print("  Your microphone:          (disabled)")
        print(f"  Screen slide capture:     {'enabled' if screen_monitor else 'disabled'}")
        if duration_seconds:
            print(f"  Auto-stop after:          {duration_seconds:.1f}s (or press Enter / q to stop early)")
        elif stop_event is None:
            print("  Press ENTER (or 'q') to stop recording and generate notes.")

        tracks = [("Meeting audio", lb_stream, others_writer)]
        if mic_stream is not None and you_writer is not None:
            tracks.append(("Microphone", mic_stream, you_writer))
        warned: set[str] = set()
        try:
            while True:
                elapsed = time.monotonic() - start_monotonic
                if duration_seconds is not None and elapsed >= duration_seconds:
                    break
                if stop_event is not None and stop_event.is_set():
                    break

                for label, stream, writer in tracks:
                    if label in warned:
                        continue
                    try:
                        active = stream.is_active()
                    except Exception:
                        active = False
                    if not active or writer.write_failed:
                        warned.add(label)
                        warn(f"{label} capture interrupted. Check your device and disk space.")

                if (
                    stop_event is None
                    and msvcrt is not None
                    and sys.stdin is not None
                    and sys.stdin.isatty()
                ):
                    while msvcrt.kbhit():
                        ch = msvcrt.getwch()
                        if ch in ("\r", "\n", "q", "Q", "\x03"):
                            raise KeyboardInterrupt

                if show_meter and sys.stdout is not None:
                    lb_bar = _level_bar(others_writer.current_level)
                    if you_writer is not None:
                        mic_bar = _level_bar(you_writer.current_level)
                        line = (
                            f"\rRecording [{_format_hms(elapsed)}] | "
                            f"You: [{mic_bar}] | Others: [{lb_bar}]   "
                        )
                    else:
                        line = f"\rRecording [{_format_hms(elapsed)}] | Others: [{lb_bar}]   "
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    others_writer.current_level *= 0.6
                    if you_writer is not None:
                        you_writer.current_level *= 0.6

                time.sleep(0.2)
        except KeyboardInterrupt:
            pass
        finally:
            if show_meter and sys.stdout is not None:
                sys.stdout.write("\n")
                sys.stdout.flush()
            cleanup.close()
            if screen_monitor is not None:
                captured_screenshots = screen_monitor.to_metadata_list()
                if callable(on_screen_monitor):
                    on_screen_monitor(None)

    ended_dt = datetime.now().astimezone()
    duration = max(0.0, time.monotonic() - start_monotonic)

    session = RecordingSession(
        session_id=session_id,
        title=title,
        platform=platform,
        started_at=started_dt.isoformat(),
        ended_at=ended_dt.isoformat(),
        duration_seconds=round(duration, 2),
        others_wav=others_wav,
        you_wav=you_wav,
        meta_path=meta_path,
        loopback_device=str(lb_info["name"]),
        mic_device=str(mic_info["name"]) if mic_info is not None else None,
        screenshots_dir=screenshots_dir if captured_screenshots else None,
        screenshots=captured_screenshots,
    )

    meta_payload = {
        "session_id": session.session_id,
        "title": session.title,
        "platform": session.platform,
        "started_at": session.started_at,
        "ended_at": session.ended_at,
        "duration_seconds": session.duration_seconds,
        "others_wav": str(session.others_wav),
        "you_wav": str(session.you_wav) if session.you_wav else None,
        "loopback_device": session.loopback_device,
        "mic_device": session.mic_device,
        "screenshots_dir": str(screenshots_dir) if captured_screenshots and screenshots_dir else None,
        "screenshots": captured_screenshots,
    }
    if track_pending:
        meta_payload["recording_pending"] = True
    write_json_atomic(meta_path, meta_payload)
    print(f"Recording saved ({_format_hms(duration)}): {meta_path.name}")
    return session
