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

from .config import AppConfig, DEFAULT_CONFIG
from .gemini_client import (
    GeminiMeetingAnalysis,
    analyze_meeting_with_gemini,
    archive_session_wavs,
    summarize_transcript_with_gemini,
)
from .transcriber import (
    TranscriptResult,
    format_timestamp,
    format_transcript_text,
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
                "and open questions from this meeting transcript segment. Return ONLY JSON with key "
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
        "Return ONLY valid JSON with these exact keys:\n"
        '  "suggested_title": string (3 to 7 words describing the actual meeting topic, title case),\n'
        '  "executive_summary": string (2 to 4 crisp sentences summarizing purpose, outcome, and next steps),\n'
        '  "key_decisions": list of concise strings (empty list if none were made),\n'
        '  "action_items": list of objects with keys "owner", "task", "due" (use "You" if the speaker labeled You committed to it, otherwise the person/team mentioned; use "TBD" if no deadline was mentioned; empty list if none),\n'
        '  "discussion_notes": list of concise thematic bullet strings covering the key topics discussed,\n'
        '  "open_questions": list of unresolved questions or follow-ups (empty list if none).\n\n'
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

    actions: list[dict[str, str]] = []
    decisions: list[str] = []
    questions: list[str] = []
    highlights: list[str] = []

    seen_actions: set[str] = set()
    seen_decisions: set[str] = set()
    seen_questions: set[str] = set()

    for seg in transcript.segments:
        ts = format_timestamp(seg.start)
        for sent in _split_sentences(seg.text):
            low = sent.lower()
            if len(sent) < 8:
                continue

            if sent.endswith("?") and low not in seen_questions:
                seen_questions.add(low)
                questions.append(f"[{ts}] **{seg.speaker}:** {sent}")

            if any(p.search(sent) for p in _DECISION_PATTERNS) and low not in seen_decisions:
                seen_decisions.add(low)
                decisions.append(f"[{ts}] {sent}")

            if any(p.search(sent) for p in _ACTION_PATTERNS) and low not in seen_actions:
                seen_actions.add(low)
                owner = "You" if (seg.speaker == "You" and re.search(r"\b(i['’]?ll|i will)\b", low)) else seg.speaker
                actions.append({"owner": owner, "task": f"{sent} *(at {ts})*", "due": "TBD"})

        if len(seg.text.split()) >= 5:
            highlights.append(f"[{ts}] **{seg.speaker}:** {seg.text}")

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


def _relative_screenshot_link(session_id: str, filename: str) -> str:
    return f"../screenshots/{session_id}/{filename}"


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
    transcript_text = format_transcript_text(transcript.segments)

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
        "## Meeting Details",
        f"- **Date:** {transcript.started_at or date_display}",
        f"- **Platform:** {transcript.platform}",
        f"- **Duration:** {_format_duration_human(transcript.duration_seconds)}",
        f"- **Transcript:** `{transcript.txt_path.name}`",
        "",
        "## Executive Summary",
        str(extracted.get("executive_summary", "")).strip() or "_No summary generated._",
        "",
        "## Action Items",
    ]

    action_items = extracted.get("action_items") or []
    if action_items:
        for item in action_items:
            if isinstance(item, dict):
                owner = str(item.get("owner") or "Unassigned").strip()
                task = str(item.get("task") or "").strip()
                due = str(item.get("due") or "TBD").strip()
                if task:
                    lines.append(f"- [ ] **[{owner}]** {task} *(Due: {due})*")
            elif str(item).strip():
                lines.append(f"- [ ] {str(item).strip()}")
    else:
        lines.append("- _No explicit action items detected._")

    lines.extend(["", "## Key Decisions"])
    decisions = extracted.get("key_decisions") or []
    if decisions:
        for d in decisions:
            if str(d).strip():
                lines.append(f"- {str(d).strip()}")
    else:
        lines.append("- _No explicit decisions detected._")

    lines.extend(["", "## Open Questions & Follow-Ups"])
    questions = extracted.get("open_questions") or []
    if questions:
        for q in questions:
            if str(q).strip():
                lines.append(f"- {str(q).strip()}")
    else:
        lines.append("- _None detected._")

    lines.extend(["", "## Discussion Notes"])
    notes = extracted.get("discussion_notes") or []
    if notes:
        for n in notes:
            if str(n).strip():
                lines.append(f"- {str(n).strip()}")
    else:
        lines.append("- _No discussion notes captured._")

    if valid_shots:
        # Cap offline fallback notes to at most 6 evenly sampled key screenshots
        import numpy as np

        if len(valid_shots) > 6:
            idxs = np.linspace(0, len(valid_shots) - 1, num=6, dtype=int)
            display_shots = [valid_shots[int(i)] for i in idxs]
        else:
            display_shots = valid_shots

        lines.extend(["", "## Sampled Screen Slides (Offline Fallback)"])
        for shot in display_shots:
            ts_label = str(shot.get("timestamp_label", "00:00"))
            fname = str(shot["filename"])
            win = str(shot.get("window_title") or "").strip()
            caption = f"Screen at {ts_label}" + (f" ({win})" if win else "")
            rel = _relative_screenshot_link(transcript.session_id, fname)
            lines.append(f"### [{ts_label}] {win or 'Captured Screen'}")
            lines.append(f"![{caption}]({rel})")
            lines.append("")

    lines.extend(
        [
            "",
            "## Full Transcript",
            "<details>",
            "<summary>Click to expand full timestamped transcript</summary>",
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
    shots_by_name: dict[str, dict[str, Any]] = {
        str(s["filename"]): s
        for s in screenshots_meta
        if s.get("filename") and Path(str(s.get("path", ""))).exists()
    }
    referenced_files: set[str] = set()

    date_display = tr.started_at[:10] if tr.started_at else datetime.now().strftime("%Y-%m-%d")
    generated_at = datetime.now().astimezone().isoformat(timespec="seconds")
    transcript_text = format_transcript_text(tr.segments)

    lines: list[str] = [
        "---",
        f'title: "{final_title.replace(chr(34), chr(39))}"',
        f"date: {date_display}",
        f"platform: {tr.platform}",
        f"language: {tr.language}",
        f"duration_seconds: {tr.duration_seconds}",
        f"session_id: {tr.session_id}",
        f"summary_engine: gemini:{analysis.model_used}",
        f"speakers_count: {len(analysis.participants)}",
        f"screenshots_count: {len(shots_by_name)}",
        f"generated_at: {generated_at}",
        "---",
        "",
        f"# {final_title}",
        "",
        "## Meeting Details",
        f"- **Date:** {tr.started_at or date_display}",
        f"- **Platform:** {tr.platform}",
        f"- **Language:** {tr.language}",
        f"- **Duration:** {_format_duration_human(tr.duration_seconds)}",
        f"- **Engine:** Gemini (`{analysis.model_used}`, audio + {len(shots_by_name)} screenshot(s))",
        f"- **Transcript:** `{tr.txt_path.name}`",
        "",
        "## Executive Summary",
        analysis.executive_summary or "_No summary generated._",
        "",
    ]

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

    lines.append("## Action Items")
    if analysis.action_items:
        for item in analysis.action_items:
            if isinstance(item, dict):
                owner = str(item.get("owner") or "Unassigned").strip()
                task = str(item.get("task") or "").strip()
                due = str(item.get("due") or "TBD").strip()
                if task:
                    lines.append(f"- [ ] **[{owner}]** {task} *(Due: {due})*")
            elif str(item).strip():
                lines.append(f"- [ ] {str(item).strip()}")
    else:
        lines.append("- _No explicit action items detected._")

    lines.extend(["", "## Key Decisions"])
    if analysis.key_decisions:
        for d in analysis.key_decisions:
            lines.append(f"- {d}")
    else:
        lines.append("- _No explicit decisions detected._")

    lines.extend(["", "## Open Questions & Follow-Ups"])
    if analysis.open_questions:
        for q in analysis.open_questions:
            lines.append(f"- {q}")
    else:
        lines.append("- _None detected._")

    lines.extend(["", "## Discussion Notes & Visual Context"])
    if analysis.discussion_notes:
        for note in analysis.discussion_notes:
            if isinstance(note, dict):
                topic = str(note.get("topic") or "Discussion").strip()
                ts = str(note.get("timestamp") or "").strip()
                summary = str(note.get("summary") or "").strip()
                shot_file = str(note.get("screenshot_file") or "").strip()
                visual_ctx = str(note.get("visual_context") or "").strip()

                ts_prefix = f"[{ts}] " if ts else ""
                lines.append(f"### {ts_prefix}{topic}")
                if summary:
                    lines.append(summary)
                if visual_ctx:
                    lines.append(f"> **On screen:** {visual_ctx}")
                if shot_file and shot_file in shots_by_name:
                    referenced_files.add(shot_file)
                    rel = _relative_screenshot_link(tr.session_id, shot_file)
                    lines.append("")
                    lines.append(f"![{topic} ({ts or shot_file})]({rel})")
                lines.append("")
            elif str(note).strip():
                lines.append(f"- {str(note).strip()}")
    else:
        lines.append("- _No discussion notes captured._")

    lines.extend(
        [
            "",
            "## Full Speaker-Attributed Transcript",
            "<details>",
            "<summary>Click to expand full timestamped transcript</summary>",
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
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    screenshots_meta = meta.get("screenshots") or []
    has_gemini_key = bool(use_gemini and config.get_gemini_api_key())
    note_path: Path | None = None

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
        except Exception as exc:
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

    if archive_audio:
        try:
            archive_session_wavs(meta_path)
        except Exception as exc:
            logging.warning("WAV-to-MP3 archival skipped: %s", exc)

    return note_path
