"""Generate structured local Markdown meeting notes from transcripts.

Uses local Ollama on your RTX 4050 GPU by default (auto-starting the Ollama
service silently if installed) for real executive summaries, decisions,
action items, and auto-generated meeting titles — with an automatic offline
heuristic fallback if Ollama is unavailable.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import AppConfig, DEFAULT_CONFIG, write_json_atomic
from .recorder import recover_recording
from .minutes import MINUTES_PROMPT, MINUTES_SCHEMA, render_minutes
from .gemini_client import (
    GeminiMeetingAnalysis,
    analyze_meeting_with_gemini,
    archive_session_wavs,
    summarize_transcript_with_gemini,
)
from .transcriber import (
    TranscriptResult,
    format_timestamp,
    transcribe_session,
)

_ACTION_PATTERNS = [
    re.compile(r"\b(i['’]?ll|i will|we['’]?ll|we will|we need to|need to|have to|should|must)\b", re.I),
    re.compile(r"\b(action item|follow up|follow-up|next step|todo|to-do|please send|can you|could you|let['’]?s make sure|assign|owner|deadline|by friday|by monday|by tomorrow|next week)\b", re.I),
]

_DECISION_PATTERNS = [
    re.compile(r"\b(decided|decision|agreed|agree to|let['’]?s go with|approved|finalized|settled on|we['’]?re going to|plan is to|confirmed)\b", re.I),
]

_GENERIC_TITLES = {"meeting", "quick meeting", "teams meeting", "google meet", "call"}


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower()).strip("-")
    return slug[:60] or "meeting"


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _format_duration_human(seconds: float) -> str:
    total = int(round(seconds))
    mins, secs = divmod(total, 60)
    hrs, mins = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs}h {mins}m {secs}s"
    if mins > 0:
        return f"{mins}m {secs}s"
    return f"{secs}s"


def _find_ollama_exe() -> Path | None:
    which = shutil.which("ollama")
    if which:
        return Path(which)
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        candidate = Path(local_app) / "Programs" / "Ollama" / "ollama.exe"
        if candidate.exists():
            return candidate
    return None


def _ollama_list_models(base_url: str, timeout: float = 0.5) -> list[str] | None:
    try:
        req = urllib.request.Request(f"{base_url.rstrip('/')}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return [str(m.get("name", "")) for m in data.get("models", []) if m.get("name")]
    except Exception:
        return None


def _ensure_ollama_running(config: AppConfig) -> list[str] | None:
    """Return available Ollama model names, fast-failing in <0.5s if not installed."""
    exe = _find_ollama_exe()
    models = _ollama_list_models(config.ollama_base_url, timeout=0.4)
    if models is not None:
        return models
    if exe is None:
        return None

    env = os.environ.copy()
    ollama_models_dir = config.models_dir / "ollama"
    if ollama_models_dir.exists() and not env.get("OLLAMA_MODELS"):
        env["OLLAMA_MODELS"] = str(ollama_models_dir)

    creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    try:
        subprocess.Popen(
            [str(exe), "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
            creationflags=creationflags,
        )
    except Exception:
        return None

    for _ in range(15):
        time.sleep(0.5)
        models = _ollama_list_models(config.ollama_base_url, timeout=2.0)
        if models is not None:
            return models
    return None


def _pick_ollama_model(requested: str, installed: list[str]) -> str | None:
    if not installed:
        return None
    if requested in installed:
        return requested
    req_base = requested.split(":")[0].lower()
    for name in installed:
        if name.split(":")[0].lower() == req_base:
            return name
    return installed[0]


def _call_ollama_json(
    base_url: str,
    model: str,
    prompt: str,
    num_ctx: int = 8192,
    timeout: int = 180,
) -> dict[str, Any] | None:
    body = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "format": "json",
            "stream": False,
            "keep_alive": "2m",
            "options": {
                "num_ctx": num_ctx,
                "temperature": 0.2,
            },
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/generate",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
            parsed = json.loads(raw.get("response", "{}"))
            if isinstance(parsed, dict):
                return parsed
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return None
    return None


def _summarize_with_ollama(
    transcript_text: str,
    title: str,
    ollama_model: str,
    config: AppConfig,
) -> tuple[dict[str, Any] | None, str | None]:
    """Summarize transcript using local Ollama (with chunking for >1hr calls)."""
    installed = _ensure_ollama_running(config)
    if not installed:
        return None, None

    chosen = _pick_ollama_model(ollama_model, installed)
    if not chosen:
        return None, None

    # For very long meetings (>22,000 chars ~35+ min), condense chunks first
    text_for_final = transcript_text
    if len(transcript_text) > 22000:
        chunk_size = 18000
        chunk_summaries: list[str] = []
        for idx in range(0, len(transcript_text), chunk_size):
            chunk = transcript_text[idx : idx + chunk_size]
            chunk_prompt = (
                "Extract all key discussion points, decisions, action items (with owners & deadlines), "
                "and open questions. Preserve timestamped verbatim source quotes and speakers. Return ONLY JSON with key "
                '"segment_notes" (a concise multi-bullet string preserving all concrete facts, names, '
                "numbers, decisions, and tasks).\n\n"
                f"Segment:\n{chunk}\n"
            )
            res = _call_ollama_json(config.ollama_base_url, chosen, chunk_prompt, num_ctx=8192)
            if res and res.get("segment_notes"):
                chunk_summaries.append(str(res["segment_notes"]))
        if chunk_summaries:
            text_for_final = "\n\n---\n\n".join(chunk_summaries)

    final_prompt = (
        "You are an expert executive assistant writing clean, concise, accurate meeting notes.\n"
        "Analyze the transcript carefully. Fix obvious speech-to-text typos in your summary when clear "
        "from context, but NEVER invent facts, decisions, or action items that were not spoken.\n"
        f"{MINUTES_PROMPT}\n"
        "Return JSON with suggested_title, executive_summary and the following fields:\n"
        f"{MINUTES_SCHEMA}\n"
        f"Current title: {title}\n\n"
        f"Transcript:\n{text_for_final[:24000]}\n"
    )

    parsed = _call_ollama_json(config.ollama_base_url, chosen, final_prompt, num_ctx=8192)
    if parsed and "executive_summary" in parsed:
        return parsed, chosen
    return None, None


def _heuristic_extract(transcript: TranscriptResult) -> dict[str, Any]:
    """Offline rule-based fallback if Ollama is not running."""
    if not transcript.segments:
        return {
            "suggested_title": "",
            "executive_summary": "No speech was detected in this recording.",
            "key_decisions": [],
            "action_items": [],
            "discussion_notes": [],
            "open_questions": [],
        }

    actions = []
    decisions = []
    questions = []
    highlights = []
    risks = []

    seen_actions: set[str] = set()
    seen_decisions: set[str] = set()
    seen_questions: set[str] = set()

    for seg in transcript.segments:
        ts = format_timestamp(seg.start)
        for sent in _split_sentences(seg.text):
            low = sent.lower()
            if len(sent) < 8:
                continue

            sources = [{"timestamp": ts, "quote": sent}]
            if re.search(r"\b(blocked by|waiting (?:for|on)|depends on|at risk|pending|delayed by)\b", low):
                risks.append({"text": sent, "sources": sources})
            if sent.endswith("?") and low not in seen_questions:
                seen_questions.add(low)
                questions.append({"text": sent, "sources": sources})

            if any(p.search(sent) for p in _DECISION_PATTERNS) and low not in seen_decisions:
                seen_decisions.add(low)
                decisions.append({"text": sent, "sources": sources})

            if not sent.endswith("?") and any(p.search(sent) for p in _ACTION_PATTERNS) and low not in seen_actions:
                seen_actions.add(low)
                committed = bool(re.search(r"\bi(?:['’]ll| will)\b", low))
                deadline = re.search(
                    r"\b(?:by |before )?(?:today|tomorrow|(?:next )?(?:Monday|Tuesday|Wednesday|Thursday|"
                    r"Friday|Saturday|Sunday)|next week)\b", sent, re.I
                )
                actions.append({
                    "owner": seg.speaker if committed else "Unassigned",
                    "task": sent,
                    "due": deadline.group() if deadline else "TBD",
                    "sources": sources,
                    "review": not committed,
                })

        if len(seg.text.split()) >= 5:
            highlights.append({
                "topic": seg.speaker, "timestamp": ts, "summary": seg.text,
                "sources": [{"timestamp": ts, "quote": seg.text}],
            })

    total_words = sum(len(s.text.split()) for s in transcript.segments)
    speakers = sorted({s.speaker for s in transcript.segments})
    summary = (
        f"Recorded **{transcript.title}** ({_format_duration_human(transcript.duration_seconds)}, "
        f"{len(transcript.segments)} speaking turns, ~{total_words} words; tracks: {', '.join(speakers)}). "
        f"Detected {len(actions)} potential action item(s), {len(decisions)} decision(s), and "
        f"{len(questions)} open question(s). *(Ollama unavailable — used offline heuristic fallback.)*"
    )

    return {
        "suggested_title": "",
        "executive_summary": summary,
        "key_decisions": decisions[:12],
        "risks": risks,
        "action_items": actions[:20],
        "discussion_notes": highlights[:25],
        "open_questions": questions[:12],
    }


def _resolve_note_title_and_stem(
    session_id: str,
    original_title: str,
    suggested_title: str,
    auto_title: bool,
) -> tuple[str, str]:
    final_title = original_title
    note_stem = session_id
    suggested = suggested_title.strip()
    if auto_title and suggested and original_title.strip().lower() in _GENERIC_TITLES:
        final_title = suggested
        m = re.match(r"^(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})_", session_id)
        if m:
            note_stem = f"{m.group(1)}_{_slugify(final_title)}"
        else:
            note_stem = f"{session_id}_{_slugify(final_title)}"
    return final_title, note_stem


def generate_markdown_notes(
    transcript: TranscriptResult,
    use_ollama: bool = True,
    ollama_model: str | None = None,
    auto_title: bool = True,
    screenshots: list[dict[str, Any]] | None = None,
    config: AppConfig = DEFAULT_CONFIG,
) -> Path:
    """Create a structured Markdown note file from a local TranscriptResult."""
    config.ensure_dirs()
    transcript_text = transcript.render_text()

    extracted: dict[str, Any] | None = None
    engine = "offline-heuristic"
    chosen_ollama_model = ollama_model or config.ollama_model

    if use_ollama and transcript.segments:
        print(f"Summarizing with local Ollama ({chosen_ollama_model})...")
        extracted, used_model = _summarize_with_ollama(
            transcript_text,
            transcript.title,
            ollama_model=chosen_ollama_model,
            config=config,
        )
        if extracted is not None and used_model:
            engine = f"ollama:{used_model}"
        else:
            print("Ollama unavailable or returned invalid response; using heuristic fallback.")

    if extracted is None:
        extracted = _heuristic_extract(transcript)

    final_title, note_stem = _resolve_note_title_and_stem(
        transcript.session_id,
        transcript.title,
        str(extracted.get("suggested_title") or ""),
        auto_title=auto_title,
    )

    date_display = transcript.started_at[:10] if transcript.started_at else datetime.now().strftime("%Y-%m-%d")
    generated_at = datetime.now().astimezone().isoformat(timespec="seconds")
    valid_shots = [
        s for s in (screenshots or []) if s.get("filename") and Path(str(s.get("path", ""))).exists()
    ]

    lines: list[str] = [
        "---",
        f'title: "{final_title.replace(chr(34), chr(39))}"',
        f"date: {date_display}",
        f"platform: {transcript.platform}",
        f"duration_seconds: {transcript.duration_seconds}",
        f"session_id: {transcript.session_id}",
        f"whisper_model: {transcript.model}",
        f"summary_engine: {engine}",
        f"screenshots_count: {len(valid_shots)}",
        f"generated_at: {generated_at}",
        "---",
        "",
        f"# {final_title}",
        "",
        *([f"> **{transcript.gap_warning}**"] if transcript.missing_ranges else []),
        *([f"> **{transcript.language_warning}**"] if transcript.language_warning else []),
        "",
        "## Executive Summary",
        str(extracted.get("executive_summary", "")).strip() or "_No summary generated._",
        "",
    ]
    lines.extend(render_minutes(transcript, extracted, valid_shots))

    lines.extend([
        "",
        "## Meeting Details",
        f"- **Date:** {transcript.started_at or date_display}",
        f"- **Platform:** {transcript.platform}",
        f"- **Duration:** {_format_duration_human(transcript.duration_seconds)}",
        f"- **Transcript:** `{transcript.txt_path.name}`",
    ])
    lines.extend(
        [
            "",
            "## Partial Transcript" if transcript.missing_ranges else "## Full Transcript",
            "<details>",
            "<summary>Click to expand timestamped transcript</summary>",
            "",
            "```text",
            transcript_text.rstrip("\n"),
            "```",
            "",
            "</details>",
            "",
        ]
    )

    note_path = config.notes_dir / f"{note_stem}.md"
    note_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Markdown notes saved: {note_path}")
    return note_path


def generate_markdown_from_gemini(
    analysis: GeminiMeetingAnalysis,
    meta_path: Path,
    auto_title: bool = True,
    config: AppConfig = DEFAULT_CONFIG,
) -> Path:
    """Render a multimodal Gemini meeting analysis with inline screenshots & speaker ID."""
    config.ensure_dirs()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    tr = analysis.transcript
    original_title = str(meta.get("title", tr.title))

    final_title, note_stem = _resolve_note_title_and_stem(
        tr.session_id,
        original_title,
        analysis.suggested_title,
        auto_title=auto_title,
    )

    screenshots_meta = meta.get("screenshots") or []
    shot_count = sum(1 for s in screenshots_meta if s.get("path") and Path(s["path"]).is_file())

    date_display = tr.started_at[:10] if tr.started_at else datetime.now().strftime("%Y-%m-%d")
    generated_at = datetime.now().astimezone().isoformat(timespec="seconds")
    transcript_text = tr.render_text()

    lines: list[str] = [
        "---",
        f'title: "{final_title.replace(chr(34), chr(39))}"',
        f"date: {date_display}",
        f"platform: {tr.platform}",
        f"language: {tr.language}",
        f"duration_seconds: {tr.duration_seconds}",
        f"session_id: {tr.session_id}",
        f"summary_engine: gemini:{analysis.model_used}",
        f'transcript_engine: "{tr.model}"',
        f"speakers_count: {len(analysis.participants)}",
        f"screenshots_count: {shot_count}",
        f"generated_at: {generated_at}",
        "---",
        "",
        f"# {final_title}",
        "",
        *([f"> **{tr.gap_warning}**"] if tr.missing_ranges else []),
        *([f"> **{tr.language_warning}**"] if tr.language_warning else []),
        "",
        "## Executive Summary",
        analysis.executive_summary or "_No summary generated._",
        "",
    ]

    lines.extend(render_minutes(tr, {
        "action_items": analysis.action_items,
        "key_decisions": analysis.key_decisions,
        "risks": analysis.risks,
        "open_questions": analysis.open_questions,
        "discussion_notes": analysis.discussion_notes,
    }, screenshots_meta))

    if analysis.participants:
        lines.append("## Participants & Identified Speakers")
        for p in analysis.participants:
            if isinstance(p, dict):
                label = str(p.get("speaker_label") or "Speaker").strip()
                ident = str(p.get("identified_as") or label).strip()
                ev = str(p.get("evidence") or "").strip()
                detail = f" — {ev}" if ev else ""
                lines.append(f"- **{label}** ({ident}){detail}")
        lines.append("")

    lines.extend([
        "",
        "## Meeting Details",
        f"- **Date:** {tr.started_at or date_display}",
        f"- **Platform:** {tr.platform}",
        f"- **Language:** {tr.language}",
        f"- **Duration:** {_format_duration_human(tr.duration_seconds)}",
        f"- **Engine:** Gemini (`{analysis.model_used}`, {shot_count} screenshot(s) saved)",
        f"- **Transcript:** `{tr.txt_path.name}`",
    ])
    lines.extend(
        [
            "",
            "## Partial Transcript" if tr.missing_ranges else "## Full Speaker-Attributed Transcript",
            "<details>",
            "<summary>Click to expand timestamped transcript</summary>",
            "",
            "```text",
            transcript_text.rstrip("\n"),
            "```",
            "",
            "</details>",
            "",
        ]
    )

    note_path = config.notes_dir / f"{note_stem}.md"
    note_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Multimodal Markdown notes saved: {note_path}")
    return note_path


def process_recording_session(
    meta_path: Path,
    use_gemini: bool = True,
    gemini_model: str | None = None,
    use_ollama: bool = True,
    ollama_model: str | None = None,
    whisper_model: str | None = None,
    whisper_device: str | None = None,
    auto_title: bool = True,
    archive_audio: bool = True,
    config: AppConfig = DEFAULT_CONFIG,
) -> Path:
    """Process a recorded session:
    1. Primary: Gemini multimodal audio + screenshots (streamed, 2-pass for >15m).
    2. Hybrid fallback: Local RTX 4050 Whisper -> Gemini text + screenshots summary.
    3. Offline fallback: Local RTX 4050 Whisper -> Ollama (if installed) -> Heuristic.
    Compresses raw WAVs to a compact stereo MP3 archive afterward to save >90% disk.
    """
    recover_recording(meta_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    screenshots_meta = meta.get("screenshots") or []
    has_gemini_key = bool(use_gemini and config.get_gemini_api_key())
    note_path: Path | None = None

    if meta.get("transcript_retry") and use_gemini and not has_gemini_key:
        raise ValueError("Configure Gemini to retry missing intervals, or use --no-gemini for a full local transcription.")

    if has_gemini_key:
        try:
            analysis = analyze_meeting_with_gemini(
                meta_path,
                model_name=gemini_model,
                config=config,
            )
            note_path = generate_markdown_from_gemini(
                analysis,
                meta_path=meta_path,
                auto_title=auto_title,
                config=config,
            )
            if analysis.transcript.missing_ranges:
                print(analysis.transcript.gap_warning)
                return note_path
        except Exception as exc:
            if json.loads(meta_path.read_text(encoding="utf-8")).get("transcript_retry"):
                raise
            logging.warning("Gemini audio processing failed (%s); falling back to local Whisper.", exc)
            print(f"Gemini audio failed ({exc}); running fast local RTX 4050 Whisper...")

    if note_path is None:
        transcript = transcribe_session(
            meta_path,
            model_name=whisper_model,
            device=whisper_device,
            config=config,
        )
        # Hybrid fallback: still summarize Whisper transcript + screenshots via Gemini if reachable
        if has_gemini_key and transcript.segments:
            try:
                print("Sending local Whisper transcript + screenshots to Gemini for AI notes...")
                hybrid_analysis = summarize_transcript_with_gemini(
                    transcript,
                    meta_path=meta_path,
                    model_name=gemini_model,
                    config=config,
                )
                note_path = generate_markdown_from_gemini(
                    hybrid_analysis,
                    meta_path=meta_path,
                    auto_title=auto_title,
                    config=config,
                )
            except Exception as exc:
                logging.warning("Gemini hybrid text summary failed (%s); using offline fallback.", exc)

        if note_path is None:
            note_path = generate_markdown_notes(
                transcript,
                use_ollama=use_ollama,
                ollama_model=ollama_model,
                auto_title=auto_title,
                screenshots=screenshots_meta,
                config=config,
            )

    if meta.get("recording_pending") or meta.get("transcript_retry"):
        meta.pop("recording_pending", None)
        meta.pop("transcript_retry", None)
        write_json_atomic(meta_path, meta)

    if archive_audio:
        try:
            archive_session_wavs(meta_path)
        except Exception as exc:
            logging.warning("WAV-to-MP3 archival skipped: %s", exc)

    return note_path
