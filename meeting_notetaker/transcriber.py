"""Local faster-whisper transcription with dual-track speaker merging."""

from __future__ import annotations

import gc
import importlib.util
import json
import os
import sys
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import av
import numpy as np

from .config import AppConfig, DEFAULT_CONFIG


@dataclass
class TranscriptSegment:
    start: float
    end: float
    speaker: str
    text: str


@dataclass
class TranscriptResult:
    session_id: str
    title: str
    platform: str
    started_at: str
    duration_seconds: float
    language: str
    model: str
    device_used: str
    segments: list[TranscriptSegment]
    json_path: Path
    txt_path: Path
    missing_ranges: list[tuple[float, float]] = field(default_factory=list)

    @property
    def language_warning(self) -> str:
        if self.model.endswith(".en"):
            return "English-only Whisper model. Check any Arabic or mixed-language speech against the recording."
        return ""

    @property
    def gap_warning(self) -> str:
        if not self.missing_ranges:
            return ""
        intervals = ", ".join(
            f"{format_timestamp(start)}–{format_timestamp(end)}"
            for start, end in self.missing_ranges
        )
        return f"Partial transcript. Missing audio intervals: {intervals}."

    def render_text(self) -> str:
        if self.missing_ranges:
            body = format_transcript_text(self.segments) if self.segments else ""
            return f"{self.gap_warning}\n\n{body}"
        return format_transcript_text(self.segments)


def _add_nvidia_dll_paths() -> None:
    """Register pip-installed NVIDIA CUDA DLL directories on Windows if present."""
    if sys.platform != "win32":
        return
    venv_root = Path(sys.executable).resolve().parent.parent
    nvidia_dir = venv_root / "Lib" / "site-packages" / "nvidia"
    if not nvidia_dir.exists():
        return
    for bin_dir in nvidia_dir.glob("*/bin"):
        if bin_dir.is_dir():
            try:
                os.add_dll_directory(str(bin_dir))
            except Exception:
                pass
            path_env = os.environ.get("PATH", "")
            if str(bin_dir) not in path_env:
                os.environ["PATH"] = f"{bin_dir};{path_env}"


def _is_effectively_silent(wav_path: Path, rms_threshold: float = 1e-4) -> bool:
    """Skip Whisper on completely silent tracks to prevent hallucinations."""
    if not wav_path.exists() or wav_path.stat().st_size <= 44:
        return True
    try:
        with wave.open(str(wav_path), "rb") as wf:
            frames = wf.readframes(wf.getnframes())
        if not frames:
            return True
        samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        if samples.size == 0:
            return True
        rms = float(np.sqrt(np.mean(samples ** 2)))
        return rms < rms_threshold
    except Exception:
        return False


def _resolve_whisper_model(requested: str, models_dir: Path) -> str:
    if requested == "distil-medium.en" and not (models_dir / requested / "model.bin").is_file():
        if (models_dir / "distil-small.en" / "model.bin").is_file():
            return "distil-small.en"
    return requested


def _load_whisper_model(
    model_name: str,
    device: str = "auto",
    compute_type: str = "auto",
    models_dir: Path | None = None,
) -> tuple[Any, str]:
    """Load faster-whisper model with automatic local cache + CUDA -> CPU fallback."""
    _add_nvidia_dll_paths()
    from faster_whisper import WhisperModel

    model_source = model_name
    local_only = False
    if models_dir is not None:
        local_candidate = models_dir / _resolve_whisper_model(model_name, models_dir)
        if local_candidate.is_dir() and (local_candidate / "model.bin").exists():
            model_source = str(local_candidate)
            local_only = True

    candidates: list[tuple[str, str]] = []
    if device == "auto":
        candidates = [
            ("cuda", "float16" if compute_type == "auto" else compute_type),
            ("cpu", "int8" if compute_type == "auto" else compute_type),
        ]
    else:
        ct = compute_type
        if ct == "auto":
            ct = "float16" if device == "cuda" else "int8"
        candidates = [(device, ct)]

    last_err: Exception | None = None
    for dev, ct in candidates:
        try:
            model = WhisperModel(
                model_source,
                device=dev,
                compute_type=ct,
                download_root=str(models_dir) if models_dir and not local_only else None,
                local_files_only=local_only,
            )
            return model, dev
        except Exception as exc:
            last_err = exc
            if device == "auto" and dev == "cuda":
                print(
                    f"CUDA unavailable ({exc}); falling back to CPU (int8)...",
                    file=sys.stderr,
                )
                continue
            raise

    raise RuntimeError(f"Failed to load Whisper model '{model_name}': {last_err}")


def _has_onnxruntime() -> bool:
    return importlib.util.find_spec("onnxruntime") is not None


def _resample_float32(audio: np.ndarray, src_rate: int, dst_rate: int = 16000) -> np.ndarray:
    if src_rate == dst_rate or audio.size == 0:
        return audio.astype(np.float32, copy=False)
    dst_len = max(1, int(round(audio.size * dst_rate / src_rate)))
    x_old = np.linspace(0.0, 1.0, num=audio.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def _load_archived_mp3_tracks(mp3_path: Path) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Decode an archived MP3 into (others_16k, you_16k) float32 tracks."""
    with av.open(str(mp3_path), mode="r") as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            return None, None
        stream = audio_streams[0]
        cctx = getattr(stream, "cctx", stream)
        is_stereo = cctx.channels >= 2
        resampler = av.AudioResampler(
            format="fltp",
            layout="stereo" if is_stereo else "mono",
            rate=16000,
        )
        left_chunks: list[np.ndarray] = []
        right_chunks: list[np.ndarray] = []
        for frame in container.decode(stream):
            for rf in resampler.resample(frame):
                arr = rf.to_ndarray()
                left_chunks.append(arr[0].astype(np.float32))
                if is_stereo and arr.shape[0] > 1:
                    right_chunks.append(arr[1].astype(np.float32))
        for rf in resampler.resample(None):
            arr = rf.to_ndarray()
            left_chunks.append(arr[0].astype(np.float32))
            if is_stereo and arr.shape[0] > 1:
                right_chunks.append(arr[1].astype(np.float32))

    others = np.concatenate(left_chunks) if left_chunks else None
    you = np.concatenate(right_chunks) if right_chunks else None
    return others, you


def _decode_audio_16k(audio_path: Path) -> np.ndarray:
    """Decode WAV or any media file (mp3/m4a/mp4/webm) to 16 kHz mono float32."""
    if audio_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(audio_path), "rb") as wf:
                sr = wf.getframerate()
                ch = wf.getnchannels()
                sw = wf.getsampwidth()
                if sw == 2:
                    raw = wf.readframes(wf.getnframes())
                    if not raw:
                        return np.empty(0, dtype=np.float32)
                    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                    if ch > 1:
                        usable = (audio.size // ch) * ch
                        audio = audio[:usable].reshape(-1, ch).mean(axis=1)
                    return _resample_float32(audio, sr, 16000)
        except Exception:
            pass

    # Fallback via PyAV (compatible with PyAV 19+ without deprecated metadata_errors)
    resampler = av.AudioResampler(format="fltp", layout="mono", rate=16000)
    chunks: list[np.ndarray] = []
    with av.open(str(audio_path), mode="r") as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            return np.empty(0, dtype=np.float32)
        for frame in container.decode(audio_streams[0]):
            for resampled in resampler.resample(frame):
                arr = resampled.to_ndarray()
                chunks.append(arr.reshape(-1).astype(np.float32))
        for resampled in resampler.resample(None):
            arr = resampled.to_ndarray()
            chunks.append(arr.reshape(-1).astype(np.float32))
    if not chunks:
        return np.empty(0, dtype=np.float32)
    return np.concatenate(chunks)


def _detect_speech_chunks_energy(
    audio: np.ndarray,
    sr: int,
    frame_ms: int = 30,
    min_silence_ms: int = 2500,
    pad_ms: int = 300,
    max_chunk_s: float = 30.0,
) -> list[tuple[int, int]]:
    """Pure-NumPy energy-based VAD that batches speech into ~20-30s GPU-friendly chunks."""
    frame_len = max(1, int(sr * frame_ms / 1000))
    n_frames = audio.size // frame_len
    if n_frames == 0:
        return []

    frames = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))

    # Adaptive threshold: above noise floor and above absolute floor
    noise_floor = float(np.percentile(rms, 15))
    threshold = max(0.004, noise_floor * 2.5)
    active = rms >= threshold
    if not np.any(active):
        return []

    min_silence_frames = max(1, int(min_silence_ms / frame_ms))
    pad_frames = max(1, int(pad_ms / frame_ms))
    max_chunk_frames = max(1, int(max_chunk_s * 1000 / frame_ms))

    # Build raw contiguous active intervals
    raw_spans: list[tuple[int, int]] = []
    in_span = False
    span_start = 0
    for i, flag in enumerate(active):
        if flag and not in_span:
            in_span = True
            span_start = i
        elif not flag and in_span:
            in_span = False
            raw_spans.append((span_start, i))
    if in_span:
        raw_spans.append((span_start, n_frames))

    # Merge nearby spans up to max_chunk_frames to avoid hundreds of tiny Whisper calls
    merged: list[tuple[int, int]] = []
    for s, e in raw_spans:
        if (
            merged
            and (s - merged[-1][1]) <= min_silence_frames
            and (e - merged[-1][0]) <= max_chunk_frames
        ):
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))

    # Add padding and split any ultra-long continuous speech cleanly
    max_chunk_samples = int(max_chunk_s * sr)
    result: list[tuple[int, int]] = []
    for s, e in merged:
        ps = max(0, (s - pad_frames) * frame_len)
        pe = min(audio.size, (e + pad_frames) * frame_len)
        if result and ps <= result[-1][1] and (pe - result[-1][0]) <= max_chunk_samples:
            ps = result[-1][0]
            result.pop()
        cur = ps
        while pe - cur > max_chunk_samples:
            result.append((cur, cur + max_chunk_samples))
            cur += max_chunk_samples
        if pe > cur:
            result.append((cur, pe))
    return result


def _transcribe_single_track(
    model: Any,
    audio_path: Path,
    speaker: str,
    language: str,
) -> list[TranscriptSegment]:
    if audio_path.suffix.lower() == ".wav" and _is_effectively_silent(audio_path):
        return []

    return _transcribe_samples(model, _decode_audio_16k(audio_path), speaker, language)


def _transcribe_samples(
    model: Any, audio: np.ndarray, speaker: str, language: str
) -> list[TranscriptSegment]:
    if audio.size == 0 or np.max(np.abs(audio)) < 1e-4:
        return []

    use_silero_vad = _has_onnxruntime()
    results: list[TranscriptSegment] = []

    if use_silero_vad:
        segments_iter, _info = model.transcribe(
            audio,
            language=language,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 400},
            beam_size=5,
            condition_on_previous_text=False,
        )
        for seg in segments_iter:
            text = seg.text.strip()
            if not text:
                continue
            results.append(
                TranscriptSegment(
                    start=round(float(seg.start), 2),
                    end=round(float(seg.end), 2),
                    speaker=speaker,
                    text=text,
                )
            )
        return results

    # Fallback without onnxruntime: use pure-NumPy energy VAD on 16 kHz audio
    sr = 16000
    spans = _detect_speech_chunks_energy(audio, sr)
    if not spans:
        return []
    for start_idx, end_idx in spans:
        offset_sec = start_idx / sr
        chunk = audio[start_idx:end_idx]
        segments_iter, _info = model.transcribe(
            chunk,
            language=language,
            vad_filter=False,
            beam_size=5,
            condition_on_previous_text=False,
            no_speech_threshold=0.6,
        )
        for seg in segments_iter:
            text = seg.text.strip()
            if not text or getattr(seg, "no_speech_prob", 0.0) > 0.75:
                continue
            results.append(
                TranscriptSegment(
                    start=round(offset_sec + float(seg.start), 2),
                    end=round(offset_sec + float(seg.end), 2),
                    speaker=speaker,
                    text=text,
                )
            )
    return results


def _merge_segments(segments: list[TranscriptSegment]) -> list[TranscriptSegment]:
    """Sort chronologically and coalesce rapid consecutive turns by the same speaker."""
    if not segments:
        return []
    ordered = sorted(segments, key=lambda s: (s.start, s.end))
    merged: list[TranscriptSegment] = [ordered[0]]
    for seg in ordered[1:]:
        prev = merged[-1]
        if seg.speaker == prev.speaker and (seg.start - prev.end) <= 1.2:
            merged[-1] = TranscriptSegment(
                start=prev.start,
                end=max(prev.end, seg.end),
                speaker=prev.speaker,
                text=f"{prev.text} {seg.text}".strip(),
            )
        else:
            merged.append(seg)
    return merged


def format_timestamp(seconds: float) -> str:
    total = max(0, int(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def format_transcript_text(segments: list[TranscriptSegment]) -> str:
    if not segments:
        return "(No speech detected in recording.)\n"
    lines = [
        f"[{format_timestamp(seg.start)}] {seg.speaker}: {seg.text}"
        for seg in segments
    ]
    return "\n".join(lines) + "\n"


def _save_transcript_files(
    result: TranscriptResult,
) -> None:
    payload = {
        "session_id": result.session_id,
        "title": result.title,
        "platform": result.platform,
        "started_at": result.started_at,
        "duration_seconds": result.duration_seconds,
        "language": result.language,
        "model": result.model,
        "device_used": result.device_used,
        "segments": [asdict(s) for s in result.segments],
    }
    result.json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    warning = f"{result.language_warning}\n\n" if result.language_warning else ""
    result.txt_path.write_text(warning + result.render_text(), encoding="utf-8")


def _transcribe_archive(model: Any, path: Path, language: str) -> list[TranscriptSegment]:
    """Note-taker stores the meeting on the left and the microphone on the right."""
    others, mic = _load_archived_mp3_tracks(path)
    if others is None:
        raise ValueError("Archive has no readable audio.")
    if mic is None:
        return _transcribe_samples(model, others, "Speaker", language)
    segments = _transcribe_samples(model, others, "Others", language)
    segments.extend(_transcribe_samples(model, mic, "You", language))
    return sorted(segments, key=lambda segment: segment.start)


def transcribe_session(
    meta_path: Path,
    model_name: str | None = None,
    device: str | None = None,
    compute_type: str | None = None,
    config: AppConfig = DEFAULT_CONFIG,
) -> TranscriptResult:
    """Transcribe a recorded meeting session (others + optional you track)."""
    config.ensure_dirs()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    chosen_model = _resolve_whisper_model(model_name or config.whisper_model, config.models_dir)
    chosen_device = device or config.device
    chosen_compute = compute_type or config.compute_type

    print(f"Loading Whisper model '{chosen_model}' (device={chosen_device})...")
    model, device_used = _load_whisper_model(
        chosen_model,
        device=chosen_device,
        compute_type=chosen_compute,
        models_dir=config.models_dir,
    )
    print(f"Transcribing on {device_used.upper()}...")

    tracks = []
    for key, speaker in (("others_wav", "Others"), ("you_wav", "You")):
        if meta.get(key) and Path(meta[key]).is_file():
            tracks.append((Path(meta[key]), speaker))

    def decode() -> list[TranscriptSegment]:
        if not tracks and meta.get("archived_mp3"):
            return _transcribe_archive(model, Path(meta["archived_mp3"]), config.language)
        if not tracks:
            raise ValueError("No recording tracks available for transcription.")
        segments = []
        for path, speaker in tracks:
            segments.extend(_transcribe_single_track(model, path, speaker, config.language))
        return segments

    try:
        segments = decode()
    except RuntimeError as exc:
        if device_used != "cuda" or chosen_device != "auto":
            raise
        print(f"CUDA decode failed ({exc}); retrying on CPU (int8)...", file=sys.stderr)
        model, device_used = _load_whisper_model(
            chosen_model, device="cpu", compute_type="int8", models_dir=config.models_dir
        )
        segments = decode()

    # Free Whisper GPU VRAM before Ollama loads its LLM on the RTX 4050
    del model
    gc.collect()

    merged = _merge_segments(segments)
    session_id = str(meta["session_id"])

    result = TranscriptResult(
        session_id=session_id,
        title=str(meta.get("title", "Meeting")),
        platform=str(meta.get("platform", "unknown")),
        started_at=str(meta.get("started_at", "")),
        duration_seconds=float(meta.get("duration_seconds", 0.0)),
        language=config.language,
        model=chosen_model,
        device_used=device_used,
        segments=merged,
        json_path=config.transcripts_dir / f"{session_id}.json",
        txt_path=config.transcripts_dir / f"{session_id}.txt",
    )
    _save_transcript_files(result)
    print(f"Transcript saved ({len(merged)} turns): {result.txt_path.name}")
    return result


def transcribe_audio_file(
    audio_path: Path,
    title: str | None = None,
    platform: str = "file",
    model_name: str | None = None,
    device: str | None = None,
    compute_type: str | None = None,
    config: AppConfig = DEFAULT_CONFIG,
) -> TranscriptResult:
    """Transcribe any standalone audio/video file (wav, mp3, m4a, mp4, etc.)."""
    config.ensure_dirs()
    audio_path = audio_path.resolve()
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    chosen_model = _resolve_whisper_model(model_name or config.whisper_model, config.models_dir)
    chosen_device = device or config.device
    chosen_compute = compute_type or config.compute_type

    print(f"Loading Whisper model '{chosen_model}' (device={chosen_device})...")
    model, device_used = _load_whisper_model(
        chosen_model,
        device=chosen_device,
        compute_type=chosen_compute,
        models_dir=config.models_dir,
    )
    print(f"Transcribing '{audio_path.name}' on {device_used.upper()}...")

    try:
        segments = _transcribe_single_track(model, audio_path, "Speaker", config.language)
    except RuntimeError as exc:
        if device_used == "cuda" and chosen_device == "auto":
            print(
                f"CUDA runtime failed during decode ({exc}); retrying on CPU (int8)...",
                file=sys.stderr,
            )
            model, device_used = _load_whisper_model(
                chosen_model,
                device="cpu",
                compute_type="int8",
                models_dir=config.models_dir,
            )
            segments = _transcribe_single_track(
                model, audio_path, "Speaker", config.language
            )
        else:
            raise

    # Free Whisper GPU VRAM before Ollama loads its LLM on the RTX 4050
    del model
    gc.collect()

    merged = _merge_segments(segments)
    session_id = audio_path.stem
    duration = merged[-1].end if merged else 0.0

    result = TranscriptResult(
        session_id=session_id,
        title=title or audio_path.stem.replace("_", " ").replace("-", " ").title(),
        platform=platform,
        started_at="",
        duration_seconds=round(duration, 2),
        language=config.language,
        model=chosen_model,
        device_used=device_used,
        segments=merged,
        json_path=config.transcripts_dir / f"{session_id}.json",
        txt_path=config.transcripts_dir / f"{session_id}.txt",
    )
    _save_transcript_files(result)
    print(f"Transcript saved ({len(merged)} turns): {result.txt_path.name}")
    return result


def load_transcript_json(json_path: Path) -> TranscriptResult:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    segments = [
        TranscriptSegment(
            start=float(s["start"]),
            end=float(s["end"]),
            speaker=str(s["speaker"]),
            text=str(s["text"]),
        )
        for s in data.get("segments", [])
    ]
    return TranscriptResult(
        session_id=str(data["session_id"]),
        title=str(data.get("title", "Meeting")),
        platform=str(data.get("platform", "unknown")),
        started_at=str(data.get("started_at", "")),
        duration_seconds=float(data.get("duration_seconds", 0.0)),
        language=str(data.get("language", "en")),
        model=str(data.get("model", "")),
        device_used=str(data.get("device_used", "")),
        segments=segments,
        json_path=json_path,
        txt_path=json_path.with_suffix(".txt"),
        missing_ranges=[(start, end) for start, end in data.get("missing_ranges", [])],
    )
