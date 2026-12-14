"""Multimodal Gemini 3.5 Flash client for meeting audio + screenshots + speaker ID.

Optimizations:
- Uses `x-goog-api-key` HTTP headers (API key never appears in URLs).
- Uses SSE streaming (`streamGenerateContent?alt=sse`) + capped thinking budget
  so long responses never hit read timeouts.
- Automatically splits meetings >15 min into 2 fast passes:
  1) Audio + screenshots -> structured notes, speakers, decisions, actions & slides.
  2) Parallel 15-min Gemini Flash-Lite chunks -> full speaker-attributed transcript.
- Provides a hybrid fallback (`summarize_transcript_with_gemini`) that turns a
  local Whisper transcript + screenshots into full multimodal notes.
- Compresses raw dual-channel WAVs into a compact stereo archive MP3 (Left=Others,
  Right=You) after processing to cut disk usage by >90% while preserving tracks.
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import logging
import re
import time
import urllib.parse
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import av
import httpx2 as httpx
import numpy as np

from .config import AppConfig, DEFAULT_CONFIG
from .transcriber import (
    TranscriptResult,
    TranscriptSegment,
    format_timestamp,
    format_transcript_text,
)

GEMINI_API_BASE = "https://generativelanguage.googleapis.com"
LONG_MEETING_THRESHOLD_SEC = 900.0  # 15 minutes
TRANSCRIPT_CHUNK_SEC = 900.0        # 15-minute parallel transcript slices
FALLBACK_LITE_MODEL = "gemini-3.5-flash-lite"


@dataclass
class GeminiMeetingAnalysis:
    suggested_title: str
    executive_summary: str
    participants: list[dict[str, str]]
    key_decisions: list[str]
    action_items: list[dict[str, str]]
    discussion_notes: list[dict[str, str]]
    open_questions: list[str]
    transcript: TranscriptResult
    model_used: str


def _gemini_headers(api_key: str, extra: dict[str, str] | None = None) -> dict[str, str]:
    headers = {"x-goog-api-key": api_key}
    if extra:
        headers.update(extra)
    return headers


def _read_wav_mono_float32(wav_path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    if not raw:
        return np.empty(0, dtype=np.float32), sr
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        usable = (arr.size // ch) * ch
        arr = arr[:usable].reshape(-1, ch).mean(axis=1)
    return arr, sr


def _resample_16k(arr: np.ndarray, src_rate: int, dst_rate: int = 16000) -> np.ndarray:
    if src_rate == dst_rate or arr.size == 0:
        return arr.astype(np.float32, copy=False)
    dst_len = max(1, int(round(arr.size * dst_rate / src_rate)))
    x_old = np.linspace(0.0, 1.0, num=arr.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
    return np.interp(x_new, x_old, arr).astype(np.float32)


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


def _load_session_tracks_16k(
    meta: dict[str, Any],
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Load (others_16k, you_16k) from raw WAVs or an archived stereo/mono MP3."""
    others: np.ndarray | None = None
    you: np.ndarray | None = None

    others_raw = meta.get("others_wav")
    if others_raw and Path(others_raw).exists() and Path(others_raw).stat().st_size > 44:
        arr, sr = _read_wav_mono_float32(Path(others_raw))
        if arr.size > 0:
            others = _resample_16k(arr, sr, 16000)

    you_raw = meta.get("you_wav")
    if you_raw and Path(you_raw).exists() and Path(you_raw).stat().st_size > 44:
        arr, sr = _read_wav_mono_float32(Path(you_raw))
        if arr.size > 0:
            you = _resample_16k(arr, sr, 16000)

    if others is None and you is None:
        arch = meta.get("archived_mp3")
        if arch and Path(arch).exists():
            return _load_archived_mp3_tracks(Path(arch))

    return others, you


def _detect_you_windows_from_array(
    audio: np.ndarray | None,
    sr: int = 16000,
    start_sec: float = 0.0,
    end_sec: float | None = None,
) -> list[str]:
    """Find approximate MM:SS-MM:SS intervals when the local microphone had speech."""
    if audio is None or audio.size == 0 or sr <= 0:
        return []

    s_idx = max(0, int(start_sec * sr))
    e_idx = audio.size if end_sec is None else min(audio.size, int(end_sec * sr))
    sub = audio[s_idx:e_idx]
    if sub.size == 0:
        return []

    win = max(1, int(sr * 0.25))  # 250 ms windows
    n = sub.size // win
    if n == 0:
        return []
    blocks = sub[: n * win].reshape(n, win)
    rms = np.sqrt(np.mean(blocks ** 2, axis=1))
    noise_floor = float(np.percentile(rms, 15))
    thresh = max(0.008, noise_floor * 3.0)
    active = rms >= thresh
    if not np.any(active):
        return []

    spans: list[tuple[float, float]] = []
    start_i: int | None = None
    for i, flag in enumerate(active):
        if flag and start_i is None:
            start_i = i
        elif not flag and start_i is not None:
            spans.append((start_i * 0.25, i * 0.25))
            start_i = None
    if start_i is not None:
        spans.append((start_i * 0.25, n * 0.25))

    merged: list[tuple[float, float]] = []
    for s, e in spans:
        if merged and (s - merged[-1][1]) <= 1.5:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))

    return [
        f"{format_timestamp(s)}-{format_timestamp(e)}"
        for s, e in merged
        if (e - s) >= 0.4
    ][:60]


def _detect_you_speaking_windows(you_wav: Path) -> list[str]:
    if not you_wav.exists() or you_wav.stat().st_size <= 44:
        return []
    audio, sr = _read_wav_mono_float32(you_wav)
    return _detect_you_windows_from_array(audio, sr=sr)


def _mix_tracks_to_pcm16(
    others: np.ndarray | None,
    you: np.ndarray | None,
) -> np.ndarray:
    tracks = [t for t in (others, you) if t is not None and t.size > 0]
    if not tracks:
        raise ValueError("No audio data available to encode.")
    max_len = max(t.size for t in tracks)
    mixed = np.zeros(max_len, dtype=np.float32)
    for t in tracks:
        mixed[: t.size] += t
    peak = float(np.max(np.abs(mixed))) if mixed.size else 0.0
    if peak > 0.98:
        mixed = mixed * (0.95 / peak)
    return np.clip(mixed * 32767.0, -32768, 32767).astype(np.int16)


def _encode_mono_pcm16_to_mp3(
    pcm: np.ndarray,
    out_mp3: Path,
    sr: int = 16000,
    bit_rate: int = 32000,
) -> tuple[Path, float]:
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    duration = round(pcm.size / float(sr), 2)
    with av.open(str(out_mp3), mode="w") as container:
        stream = container.add_stream("libmp3lame", rate=sr)
        cctx = getattr(stream, "cctx", stream)
        cctx.layout = "mono"
        cctx.bit_rate = bit_rate

        chunk_size = sr
        for offset in range(0, pcm.size, chunk_size):
            chunk = pcm[offset : offset + chunk_size]
            frame = av.AudioFrame.from_ndarray(
                chunk.reshape(1, -1), format="s16", layout="mono"
            )
            frame.sample_rate = sr
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    return out_mp3, duration


def encode_session_mp3(
    others_wav: Path | None,
    you_wav: Path | None,
    out_mp3: Path,
    bit_rate: int = 32000,
) -> tuple[Path, float]:
    """Mix available WAV tracks into a compact 16 kHz mono MP3 for fast upload."""
    others: np.ndarray | None = None
    you: np.ndarray | None = None
    if others_wav and others_wav.exists() and others_wav.stat().st_size > 44:
        arr, sr = _read_wav_mono_float32(others_wav)
        if arr.size > 0:
            others = _resample_16k(arr, sr, 16000)
    if you_wav and you_wav.exists() and you_wav.stat().st_size > 44:
        arr, sr = _read_wav_mono_float32(you_wav)
        if arr.size > 0:
            you = _resample_16k(arr, sr, 16000)

    pcm = _mix_tracks_to_pcm16(others, you)
    return _encode_mono_pcm16_to_mp3(pcm, out_mp3, sr=16000, bit_rate=bit_rate)


def archive_session_wavs(meta_path: Path) -> Path | None:
    """Compress raw dual WAVs into a single stereo archive MP3 (Left=Others, Right=You).

    Saves >90% disk space on D: while keeping separate channels intact if the
    meeting is ever re-processed later.
    """
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("archived_mp3") and Path(str(meta["archived_mp3"])).exists():
        return Path(str(meta["archived_mp3"]))

    others_raw = meta.get("others_wav")
    you_raw = meta.get("you_wav")
    others_path = Path(others_raw) if others_raw else None
    you_path = Path(you_raw) if you_raw else None

    if not ((others_path and others_path.exists()) or (you_path and you_path.exists())):
        return None

    others, you = _load_session_tracks_16k(meta)
    if others is None and you is None:
        return None

    session_id = str(meta["session_id"])
    archive_mp3 = meta_path.parent / f"{session_id}_archive.mp3"
    sr = 16000

    if others is not None and you is not None:
        max_len = max(others.size, you.size)
        left = np.zeros(max_len, dtype=np.float32)
        right = np.zeros(max_len, dtype=np.float32)
        left[: others.size] = others
        right[: you.size] = you
        stereo_i16 = np.vstack(
            [
                np.clip(left * 32767.0, -32768, 32767).astype(np.int16),
                np.clip(right * 32767.0, -32768, 32767).astype(np.int16),
            ]
        )
        with av.open(str(archive_mp3), mode="w") as container:
            stream = container.add_stream("libmp3lame", rate=sr)
            cctx = getattr(stream, "cctx", stream)
            cctx.layout = "stereo"
            cctx.bit_rate = 48000
            for offset in range(0, max_len, sr):
                chunk = stereo_i16[:, offset : offset + sr]
                frame = av.AudioFrame.from_ndarray(chunk, format="s16p", layout="stereo")
                frame.sample_rate = sr
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode(None):
                container.mux(packet)
    else:
        single = others if others is not None else you
        assert single is not None
        pcm = np.clip(single * 32767.0, -32768, 32767).astype(np.int16)
        _encode_mono_pcm16_to_mp3(pcm, archive_mp3, sr=sr, bit_rate=32000)

    if archive_mp3.exists() and archive_mp3.stat().st_size > 200:
        meta["archived_mp3"] = str(archive_mp3)
        meta["others_wav"] = None
        meta["you_wav"] = None
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if others_path and others_path.exists():
            others_path.unlink(missing_ok=True)
        if you_path and you_path.exists():
            you_path.unlink(missing_ok=True)
        logging.info(
            "Archived WAVs to %s (%.1f KB)",
            archive_mp3.name,
            archive_mp3.stat().st_size / 1024.0,
        )
        return archive_mp3
    return None


def _upload_file_to_gemini(
    client: httpx.Client,
    file_path: Path,
    mime_type: str,
    api_key: str,
    display_name: str,
) -> tuple[str, str]:
    """Upload audio via Gemini resumable Files API using x-goog-api-key header."""
    file_bytes = file_path.read_bytes()
    num_bytes = len(file_bytes)

    start_url = f"{GEMINI_API_BASE}/upload/v1beta/files"
    start_resp = client.post(
        start_url,
        headers=_gemini_headers(
            api_key,
            {
                "X-Goog-Upload-Protocol": "resumable",
                "X-Goog-Upload-Command": "start",
                "X-Goog-Upload-Header-Content-Length": str(num_bytes),
                "X-Goog-Upload-Header-Content-Type": mime_type,
                "Content-Type": "application/json",
            },
        ),
        json={"file": {"display_name": display_name}},
        timeout=30.0,
    )
    if start_resp.status_code >= 400:
        raise RuntimeError(
            f"Gemini Files API start failed ({start_resp.status_code}): {start_resp.text[:300]}"
        )
    upload_url = start_resp.headers.get("x-goog-upload-url")
    if not upload_url:
        raise RuntimeError("Gemini Files API did not return an upload URL.")

    upload_resp = client.post(
        upload_url,
        headers={
            "Content-Length": str(num_bytes),
            "X-Goog-Upload-Offset": "0",
            "X-Goog-Upload-Command": "upload, finalize",
        },
        content=file_bytes,
        timeout=httpx.Timeout(connect=30.0, read=180.0, write=300.0, pool=30.0),
    )
    if upload_resp.status_code >= 400:
        raise RuntimeError(
            f"Gemini Files API upload failed ({upload_resp.status_code}): {upload_resp.text[:300]}"
        )
    payload = upload_resp.json()
    file_obj = payload.get("file") or payload
    file_name = str(file_obj["name"])
    file_uri = str(file_obj["uri"])
    state = str(file_obj.get("state", "ACTIVE"))

    poll_url = f"{GEMINI_API_BASE}/v1beta/{file_name}"
    deadline = time.monotonic() + 90.0
    while state == "PROCESSING" and time.monotonic() < deadline:
        time.sleep(2.0)
        info_resp = client.get(poll_url, headers=_gemini_headers(api_key), timeout=20.0)
        if info_resp.status_code < 400:
            info = info_resp.json()
            state = str(info.get("state", "ACTIVE"))
            file_uri = str(info.get("uri", file_uri))

    if state != "ACTIVE":
        raise RuntimeError(f"Gemini file processing ended in state={state}")

    return file_name, file_uri


def _delete_gemini_file(client: httpx.Client, file_name: str, api_key: str) -> None:
    try:
        url = f"{GEMINI_API_BASE}/v1beta/{file_name}"
        client.delete(url, headers=_gemini_headers(api_key), timeout=15.0)
    except Exception:
        logging.debug("Failed to delete temporary Gemini file %s", file_name, exc_info=True)


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S).strip()
    return text


def _stream_generate_json(
    client: httpx.Client,
    api_key: str,
    model: str,
    parts: list[dict[str, Any]],
    thinking_budget: int | None = 1024,
    allow_lite_fallback: bool = True,
) -> tuple[dict[str, Any], str]:
    """Call Gemini streamGenerateContent?alt=sse with retries & timeout resilience."""
    models_to_try = [model]
    if allow_lite_fallback and model != FALLBACK_LITE_MODEL:
        models_to_try.append(FALLBACK_LITE_MODEL)

    last_err: Exception | None = None
    timeout = httpx.Timeout(connect=30.0, read=120.0, write=180.0, pool=30.0)

    for candidate in models_to_try:
        # Try with capped thinkingBudget first; if a model rejects thinkingConfig (400), retry without it
        budget_attempts = [thinking_budget, None] if thinking_budget is not None else [None]
        for budget in budget_attempts:
            gen_config: dict[str, Any] = {
                "responseMimeType": "application/json",
                "temperature": 0.2,
            }
            if budget is not None:
                gen_config["thinkingConfig"] = {"thinkingBudget": budget}

            url = (
                f"{GEMINI_API_BASE}/v1beta/models/"
                f"{urllib.parse.quote(candidate)}:streamGenerateContent?alt=sse"
            )
            payload = {
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": gen_config,
            }

            try:
                text_chunks: list[str] = []
                with client.stream(
                    "POST",
                    url,
                    headers=_gemini_headers(api_key, {"Content-Type": "application/json"}),
                    json=payload,
                    timeout=timeout,
                ) as resp:
                    if resp.status_code >= 400:
                        err_body = resp.read().decode("utf-8", errors="ignore")
                        try:
                            err_msg = json.loads(err_body).get("error", {}).get("message") or err_body
                        except Exception:
                            err_msg = err_body
                        if resp.status_code == 400 and budget is not None and "thinking" in err_msg.lower():
                            logging.info("Model %s does not accept thinkingBudget; retrying without it.", candidate)
                            continue
                        err = RuntimeError(f"Gemini HTTP {resp.status_code} ({candidate}): {err_msg[:300]}")
                        last_err = err
                        if resp.status_code in (404, 429, 500, 502, 503, 504):
                            break  # try next candidate model
                        raise err

                    for line in resp.iter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str or data_str == "[DONE]":
                            continue
                        try:
                            event = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        for cand in event.get("candidates") or []:
                            for part in cand.get("content", {}).get("parts", []):
                                if part.get("thought"):
                                    continue
                                txt = part.get("text")
                                if txt:
                                    text_chunks.append(str(txt))

                raw_text = _strip_json_fences("".join(text_chunks))
                if not raw_text:
                    raise RuntimeError(f"Gemini ({candidate}) returned empty streamed response.")
                parsed = json.loads(raw_text)
                if not isinstance(parsed, dict):
                    raise RuntimeError(f"Gemini ({candidate}) returned non-object JSON.")
                return parsed, candidate
            except (httpx.TimeoutException, httpx.NetworkError, TimeoutError, json.JSONDecodeError) as exc:
                last_err = exc
                logging.warning("Gemini stream error on %s (%s); trying fallback if available.", candidate, exc)
                break

    raise last_err or RuntimeError("Gemini request failed.")


def _sample_screenshots(
    screenshots: list[dict[str, Any]], max_images: int = 20
) -> list[dict[str, Any]]:
    valid = [s for s in screenshots if s.get("path") and Path(str(s["path"])).exists()]
    if len(valid) <= max_images:
        return valid
    indices = np.linspace(0, len(valid) - 1, num=max_images, dtype=int)
    return [valid[int(i)] for i in indices]


def _append_screenshot_parts(
    parts: list[dict[str, Any]], sampled_shots: list[dict[str, Any]]
) -> None:
    for shot in sampled_shots:
        shot_path = Path(str(shot["path"]))
        b64 = base64.b64encode(shot_path.read_bytes()).decode("ascii")
        parts.append(
            {
                "text": (
                    f'Screenshot at [{shot.get("timestamp_label", "00:00")}] '
                    f'filename="{shot.get("filename", shot_path.name)}" '
                    f'(window: "{shot.get("window_title", "")}"):'
                )
            }
        )
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64}})


def _parse_timestamp_to_seconds(ts: str) -> float:
    parts = [p for p in re.split(r"[:.]", str(ts).strip()) if p.isdigit()]
    try:
        if len(parts) == 3:
            return float(int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2]))
        if len(parts) == 2:
            return float(int(parts[0]) * 60 + int(parts[1]))
        if len(parts) == 1:
            return float(int(parts[0]))
    except ValueError:
        pass
    return 0.0


def _segments_from_raw_turns(
    raw_transcript: list[Any], offset_seconds: float = 0.0
) -> list[TranscriptSegment]:
    segments: list[TranscriptSegment] = []
    for idx, turn in enumerate(raw_transcript):
        if not isinstance(turn, dict):
            continue
        start_s = offset_seconds + _parse_timestamp_to_seconds(str(turn.get("timestamp", "00:00")))
        end_s = start_s
        if idx + 1 < len(raw_transcript) and isinstance(raw_transcript[idx + 1], dict):
            next_s = offset_seconds + _parse_timestamp_to_seconds(
                str(raw_transcript[idx + 1].get("timestamp", "00:00"))
            )
            end_s = max(start_s, next_s)
        text = str(turn.get("text", "")).strip()
        if text:
            segments.append(
                TranscriptSegment(
                    start=round(start_s, 2),
                    end=round(end_s, 2),
                    speaker=str(turn.get("speaker") or "Speaker").strip(),
                    text=text,
                )
            )
    return segments


def _transcribe_long_meeting_chunks(
    mixed_pcm: np.ndarray,
    you_audio: np.ndarray | None,
    participants: list[dict[str, Any]],
    session_id: str,
    api_key: str,
    work_dir: Path,
) -> list[TranscriptSegment]:
    """Pass 2 for meetings >15 min: parallel 15-min Gemini Flash-Lite transcription."""
    sr = 16000
    chunk_samples = int(TRANSCRIPT_CHUNK_SEC * sr)
    ranges: list[tuple[int, int, int]] = []
    for idx, start_i in enumerate(range(0, mixed_pcm.size, chunk_samples)):
        end_i = min(mixed_pcm.size, start_i + chunk_samples)
        if end_i - start_i >= sr:  # skip tiny <1s tail
            ranges.append((idx, start_i, end_i))

    participant_names = ", ".join(
        f"{p.get('speaker_label', '')} ({p.get('identified_as', '')})"
        for p in participants
        if isinstance(p, dict)
    ) or "You, Speaker 1, Speaker 2"

    def _run_slice(idx: int, start_i: int, end_i: int) -> tuple[int, list[TranscriptSegment]]:
        offset_sec = start_i / float(sr)
        end_sec = end_i / float(sr)
        slice_mp3 = work_dir / f"{session_id}_slice{idx}.mp3"
        _encode_mono_pcm16_to_mp3(mixed_pcm[start_i:end_i], slice_mp3, sr=sr, bit_rate=32000)

        you_slice_windows = _detect_you_windows_from_array(
            you_audio, sr=sr, start_sec=offset_sec, end_sec=end_sec
        )
        you_hint = (
            f"The local user ('You') spoke around slice timestamps: {', '.join(you_slice_windows)}."
            if you_slice_windows
            else "Label the local user as 'You' if recognizable."
        )
        prompt = (
            "Transcribe this meeting audio segment accurately with speaker attribution.\n"
            "Speakers may speak English, Egyptian colloquial Arabic (العامية المصرية), or code-switch "
            "freely between Egyptian Arabic and English technical/business terms.\n"
            "- Write Egyptian Arabic naturally in Arabic script as spoken (do NOT use Franco-Arab Latin "
            "transliteration and do NOT convert colloquial Egyptian into stiff formal Arabic).\n"
            "- Keep spoken English words, technical terms, sheet codes, and numbers in English inline.\n"
            f"Known participants from this meeting: {participant_names}.\n"
            f"{you_hint}\n"
            "Timestamps MUST be relative to the start of THIS audio clip starting at 00:00.\n"
            'Return ONLY valid JSON: {"transcript": [{"timestamp": "MM:SS", "speaker": "Name or You or Speaker 1", "text": "..."}]}\n'
        )
        uploaded_name: str | None = None
        try:
            with httpx.Client() as client:
                uploaded_name, file_uri = _upload_file_to_gemini(
                    client, slice_mp3, "audio/mpeg", api_key, f"{session_id}_s{idx}.mp3"
                )
                parts = [
                    {"file_data": {"mime_type": "audio/mpeg", "file_uri": file_uri}},
                    {"text": prompt},
                ]
                parsed, _ = _stream_generate_json(
                    client,
                    api_key,
                    FALLBACK_LITE_MODEL,
                    parts,
                    thinking_budget=0,
                    allow_lite_fallback=False,
                )
                segs = _segments_from_raw_turns(
                    parsed.get("transcript") or [], offset_seconds=offset_sec
                )
                return idx, segs
        finally:
            if uploaded_name:
                with httpx.Client() as cleanup_client:
                    _delete_gemini_file(cleanup_client, uploaded_name, api_key)
            slice_mp3.unlink(missing_ok=True)

    print(f"Pass 2: Transcribing {len(ranges)} parallel 15-min slice(s) via {FALLBACK_LITE_MODEL}...")
    ordered_results: dict[int, list[TranscriptSegment]] = {}
    with ThreadPoolExecutor(max_workers=min(3, max(1, len(ranges)))) as pool:
        futures = [pool.submit(_run_slice, idx, s, e) for idx, s, e in ranges]
        for fut in as_completed(futures):
            try:
                slice_idx, segs = fut.result()
                ordered_results[slice_idx] = segs
            except Exception as exc:
                logging.warning("Parallel transcript slice failed: %s", exc)

    all_segments: list[TranscriptSegment] = []
    for idx in sorted(ordered_results):
        all_segments.extend(ordered_results[idx])
    return all_segments


def _save_gemini_transcript_files(
    tr_result: TranscriptResult,
    participants: list[dict[str, Any]],
    screenshots_meta: list[dict[str, Any]],
) -> None:
    tr_payload = {
        "session_id": tr_result.session_id,
        "title": tr_result.title,
        "platform": tr_result.platform,
        "started_at": tr_result.started_at,
        "duration_seconds": tr_result.duration_seconds,
        "language": tr_result.language,
        "model": tr_result.model,
        "device_used": tr_result.device_used,
        "participants": participants,
        "screenshots": screenshots_meta,
        "segments": [
            {
                "start": s.start,
                "end": s.end,
                "speaker": s.speaker,
                "text": s.text,
            }
            for s in tr_result.segments
        ],
    }
    tr_result.json_path.write_text(json.dumps(tr_payload, indent=2), encoding="utf-8")
    tr_result.txt_path.write_text(format_transcript_text(tr_result.segments), encoding="utf-8")


def analyze_meeting_with_gemini(
    meta_path: Path,
    api_key: str | None = None,
    model_name: str | None = None,
    config: AppConfig = DEFAULT_CONFIG,
) -> GeminiMeetingAnalysis:
    """Send meeting audio + screenshots to Gemini with streaming & 2-pass long-call mode."""
    config.ensure_dirs()
    key = api_key or config.get_gemini_api_key()
    if not key:
        raise ValueError("GEMINI_API_KEY is not configured.")

    model = model_name or config.get_gemini_model()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    session_id = str(meta["session_id"])
    title = str(meta.get("title", "Meeting"))
    platform = str(meta.get("platform", "teams-or-meet"))
    started_at = str(meta.get("started_at", ""))

    others_audio, you_audio = _load_session_tracks_16k(meta)
    mixed_pcm = _mix_tracks_to_pcm16(others_audio, you_audio)
    you_windows = _detect_you_windows_from_array(you_audio, sr=16000)

    tmp_mp3 = config.recordings_dir / f"{session_id}_upload.mp3"
    mp3_path, duration = _encode_mono_pcm16_to_mp3(mixed_pcm, tmp_mp3, sr=16000, bit_rate=32000)
    is_long_meeting = duration > LONG_MEETING_THRESHOLD_SEC

    screenshots_meta = meta.get("screenshots") or []
    sampled_shots = _sample_screenshots(screenshots_meta, max_images=20)

    mode_label = "2-pass long-meeting" if is_long_meeting else "single-pass"
    print(
        f"Uploading audio ({mp3_path.stat().st_size / 1024:.0f} KB, {duration/60:.1f} min) + "
        f"{len(sampled_shots)} screenshot(s) to Gemini ({model}, {mode_label})..."
    )

    uploaded_file_name: str | None = None
    with httpx.Client() as client:
        try:
            uploaded_file_name, file_uri = _upload_file_to_gemini(
                client,
                mp3_path,
                mime_type="audio/mpeg",
                api_key=key,
                display_name=f"{session_id}.mp3",
            )

            you_hint = (
                "The local user ('You') spoke on their microphone around these timestamps: "
                + ", ".join(you_windows)
                + ". Label that voice as 'You'."
                if you_windows
                else "No separate local microphone speech was detected; label voices from the meeting audio clearly."
            )

            transcript_schema = (
                ""
                if is_long_meeting
                else (
                    '  "transcript": [\n'
                    '    {"timestamp": "MM:SS", "speaker": "You / Name / Speaker 1", "text": "Accurate spoken text"}\n'
                    "  ]\n"
                )
            )

            prompt_text = (
                "You are an expert executive assistant analyzing a recorded MS Teams / Google Meet call.\n"
                "You are given:\n"
                "1. The full meeting audio track.\n"
                "2. Timestamped screenshots captured automatically whenever the presenter's screen changed.\n\n"
                f"Meeting platform: {platform}\n"
                f"Current title: {title}\n"
                f"Expected spoken languages: {config.spoken_languages}\n"
                f"Speaker hint: {you_hint}\n\n"
                "CRITICAL INSTRUCTIONS:\n"
                "- LANGUAGES & EGYPTIAN ARABIC (العامية المصرية): Speakers may speak English, Egyptian colloquial "
                "Arabic (العامية المصرية), or freely code-switch between Egyptian Arabic and English technical/work terms.\n"
                f"  * Write 'suggested_title', 'executive_summary', 'participants', 'key_decisions', 'action_items', "
                f"'discussion_notes', and 'open_questions' in clear, professional {config.notes_language} "
                "(faithfully translating Egyptian Arabic points into crisp English while preserving exact names, "
                "drawing/sheet numbers, corridor/room IDs, and technical terms).\n"
                "  * For 'transcript' (if requested), transcribe EVERY turn faithfully in the EXACT language spoken: "
                "use natural Arabic script for Egyptian Arabic as spoken (NO Franco-Arab transliteration, NO forcing "
                "colloquial speech into stiff classical Arabic) and keep inline English technical terms in English.\n"
                "- SPEAKER DIARIZATION & REAL NAMES: Carefully distinguish EVERY distinct voice in the audio.\n"
                "  * Label the local user's voice as 'You'.\n"
                "  * For other voices, use their REAL NAME if it is clearly spoken in the audio (e.g. 'يا جورج' / 'Hey George...') "
                "or visibly highlighted as the active speaker in a screenshot at that timestamp; otherwise label them "
                "consistently as 'Speaker 1', 'Speaker 2', etc. NEVER guess names.\n"
                "- SCREENSHOT LINKING: Look closely at every provided screenshot (slides, tables, drawings, plans, shared docs). "
                "When a discussion topic refers to something shown on screen, set 'screenshot_file' to the exact filename "
                "provided with that screenshot (e.g. '04m12s.jpg') and explain what is visible in 'visual_context'. "
                "If no screenshot relates to a topic, set 'screenshot_file' and 'visual_context' to empty strings.\n"
                "- ACCURACY: Never invent facts, decisions, or action items that were not spoken or shown.\n\n"
                "Return ONLY valid JSON matching this exact schema:\n"
                "{\n"
                '  "detected_language": "English | Egyptian Arabic | Mixed (Egyptian Arabic & English)",\n'
                '  "suggested_title": "3 to 7 word descriptive title in English Title Case",\n'
                '  "executive_summary": "2 to 4 crisp English sentences covering purpose, key outcomes, and next steps",\n'
                '  "participants": [\n'
                '    {"speaker_label": "You", "identified_as": "You (meeting recorder)", "evidence": "Local mic track"}\n'
                "  ],\n"
                '  "key_decisions": ["Concise decision 1 in English"],\n'
                '  "action_items": [\n'
                '    {"owner": "Name or You or Team", "task": "Concrete action in English", "due": "Deadline or TBD"}\n'
                "  ],\n"
                '  "discussion_notes": [\n'
                "    {\n"
                '      "topic": "Short English topic heading",\n'
                '      "timestamp": "MM:SS",\n'
                '      "summary": "Concise English explanation of what was discussed and concluded",\n'
                '      "screenshot_file": "exact filename like 04m12s.jpg or empty string",\n'
                '      "visual_context": "What the screenshot shows (slide/drawing/numbers) or empty string"\n'
                "    }\n"
                "  ],\n"
                '  "open_questions": ["Unresolved question or follow-up in English"]'
                + (",\n" + transcript_schema if transcript_schema else "\n")
                + "}\n"
            )

            parts: list[dict[str, Any]] = [
                {"file_data": {"mime_type": "audio/mpeg", "file_uri": file_uri}},
                {"text": prompt_text},
            ]
            _append_screenshot_parts(parts, sampled_shots)

            parsed, used_model = _stream_generate_json(
                client,
                api_key=key,
                model=model,
                parts=parts,
                thinking_budget=1024,
                allow_lite_fallback=True,
            )
            model = used_model
        finally:
            if uploaded_file_name:
                _delete_gemini_file(client, uploaded_file_name, key)
            tmp_mp3.unlink(missing_ok=True)

    participants = list(parsed.get("participants") or [])
    if is_long_meeting:
        segments = _transcribe_long_meeting_chunks(
            mixed_pcm=mixed_pcm,
            you_audio=you_audio,
            participants=participants,
            session_id=session_id,
            api_key=key,
            work_dir=config.recordings_dir,
        )
    else:
        segments = _segments_from_raw_turns(parsed.get("transcript") or [])

    detected_lang = str(parsed.get("detected_language") or "English / Egyptian Arabic").strip()

    tr_result = TranscriptResult(
        session_id=session_id,
        title=str(parsed.get("suggested_title") or title).strip() or title,
        platform=platform,
        started_at=started_at,
        duration_seconds=float(meta.get("duration_seconds") or duration),
        language=detected_lang,
        model=f"gemini:{model}",
        device_used="cloud-api",
        segments=segments,
        json_path=config.transcripts_dir / f"{session_id}.json",
        txt_path=config.transcripts_dir / f"{session_id}.txt",
    )
    _save_gemini_transcript_files(tr_result, participants, screenshots_meta)

    return GeminiMeetingAnalysis(
        suggested_title=str(parsed.get("suggested_title") or "").strip(),
        executive_summary=str(parsed.get("executive_summary") or "").strip(),
        participants=participants,
        key_decisions=[str(d).strip() for d in (parsed.get("key_decisions") or []) if str(d).strip()],
        action_items=list(parsed.get("action_items") or []),
        discussion_notes=list(parsed.get("discussion_notes") or []),
        open_questions=[str(q).strip() for q in (parsed.get("open_questions") or []) if str(q).strip()],
        transcript=tr_result,
        model_used=model,
    )


def summarize_transcript_with_gemini(
    transcript: TranscriptResult,
    meta_path: Path,
    api_key: str | None = None,
    model_name: str | None = None,
    config: AppConfig = DEFAULT_CONFIG,
) -> GeminiMeetingAnalysis:
    """Hybrid fallback: send a local Whisper text transcript + screenshots to Gemini."""
    key = api_key or config.get_gemini_api_key()
    if not key:
        raise ValueError("GEMINI_API_KEY is not configured.")

    model = model_name or config.get_gemini_model()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    screenshots_meta = meta.get("screenshots") or []
    sampled_shots = _sample_screenshots(screenshots_meta, max_images=20)
    transcript_text = format_transcript_text(transcript.segments)

    prompt_text = (
        "You are an expert executive assistant summarizing a meeting from its local transcript "
        "and timestamped screen-capture slides.\n"
        "Fix obvious speech-to-text typos in your summary where clear from context, NEVER invent facts.\n"
        "Link any relevant screenshots by their exact filename and explain what was shown on screen.\n\n"
        "Return ONLY valid JSON with keys:\n"
        '  "suggested_title": string (3 to 7 words, Title Case),\n'
        '  "executive_summary": string (2 to 4 crisp sentences),\n'
        '  "participants": list of {"speaker_label", "identified_as", "evidence"},\n'
        '  "key_decisions": list of strings,\n'
        '  "action_items": list of {"owner", "task", "due"},\n'
        '  "discussion_notes": list of {"topic", "timestamp", "summary", "screenshot_file", "visual_context"},\n'
        '  "open_questions": list of strings.\n\n'
        f"Meeting platform: {transcript.platform}\n"
        f"Transcript:\n{transcript_text[:60000]}\n"
    )

    parts: list[dict[str, Any]] = [{"text": prompt_text}]
    _append_screenshot_parts(parts, sampled_shots)

    with httpx.Client() as client:
        parsed, used_model = _stream_generate_json(
            client,
            api_key=key,
            model=model,
            parts=parts,
            thinking_budget=1024,
            allow_lite_fallback=True,
        )

    return GeminiMeetingAnalysis(
        suggested_title=str(parsed.get("suggested_title") or "").strip(),
        executive_summary=str(parsed.get("executive_summary") or "").strip(),
        participants=list(parsed.get("participants") or []),
        key_decisions=[str(d).strip() for d in (parsed.get("key_decisions") or []) if str(d).strip()],
        action_items=list(parsed.get("action_items") or []),
        discussion_notes=list(parsed.get("discussion_notes") or []),
        open_questions=[str(q).strip() for q in (parsed.get("open_questions") or []) if str(q).strip()],
        transcript=transcript,
        model_used=f"{used_model}+whisper",
    )
