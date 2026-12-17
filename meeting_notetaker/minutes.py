"""Shared report sections for Gemini, Ollama and local transcript extraction."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .transcriber import TranscriptResult, format_timestamp


MINUTES_PROMPT = """
Write an English executive brief with outcomes, outstanding blockers and next steps.
Use empty arrays for absent categories. Distinguish proposals from confirmed decisions.
Group related exchanges into chronological chapters. Include precise drawing or equipment
references where they were discussed. Never infer an owner or deadline from attendance.
For every item supply sources with timestamps relative to the meeting start and short,
verbatim, contiguous quotes in the original spoken language. Use MM:SS or HH:MM:SS.
Record separate sources for request, acceptance and deadline when they occur at different
times. Mark ambiguous speakers, dates and commitments with review=true. Keep the spoken
deadline wording. A bookmark is a review cue, not proof of an assignment.
"""
MINUTES_SCHEMA = """
  "action_items": [{"owner":"You, name, team or Unassigned","task":"deliverable","due":"spoken deadline or TBD","review":false,"sources":[{"kind":"request|acceptance|deadline","timestamp":"MM:SS","quote":"exact words"}]}],
  "key_decisions": [{"text":"confirmed decision","reason":"rationale if stated","sources":[{"timestamp":"MM:SS","quote":"exact words"}]}],
  "risks": [{"text":"risk, blocker or dependency and its impact","sources":[{"timestamp":"MM:SS","quote":"exact words"}]}],
  "open_questions": [{"text":"unresolved question","sources":[{"timestamp":"MM:SS","quote":"exact words"}]}],
  "discussion_notes": [{"topic":"chapter title","timestamp":"MM:SS","summary":"what changed and why","screenshot_file":"exact supplied filename or empty","visual_context":"visible details or empty","sources":[{"timestamp":"MM:SS","quote":"exact words"}]}]
"""
VISUAL_CUE = re.compile(
    r"\b(look (?:at|here)|on (?:the )?screen|this (?:drawing|view|issue|model|option)|"
    r"as you can see|show you|right here|upload (?:it|that) here|revised layout|share my screen)\b", re.I
)


def _seconds(value: Any) -> int | None:
    stamp = str(value).strip()
    if not re.fullmatch(r"(?:\d{1,3}:)?\d{1,3}:[0-5]\d", stamp):
        return None
    parts = [int(n) for n in stamp.split(":")]
    if len(parts) == 3 and parts[-2] >= 60:
        return None
    return sum(n * 60**i for i, n in enumerate(reversed(parts)))


def _line(value: Any) -> str:
    return " ".join(str(value or "").split())


def _normalized(value: str) -> str:
    return re.sub(r"\s+", " ", value.casefold().replace("’", "'")).strip(" .,!?\"")


def _sources(item: dict, transcript: TranscriptResult) -> tuple[list[str], list[tuple[float, str]]]:
    """Only display quotations found in a real transcript turn near the supplied time."""
    lines = []
    matched_turns = []
    review = bool(item.get("review"))
    owner = _normalized(_line(item.get("owner")))
    owner_supported = False
    due = _normalized(_line(item.get("due")))
    deadline_supported = False
    for source in item.get("sources") or []:
        if not isinstance(source, dict):
            review = True
            continue
        when = _seconds(source.get("timestamp"))
        quote = _line(source.get("quote"))
        if when is None or when > transcript.duration_seconds + 1 or not _normalized(quote):
            review = True
            continue
        if any(start <= when < end for start, end in transcript.missing_ranges):
            review = True
            continue
        if len(_normalized(quote)) < 4:
            review = True
            continue
        match = re.compile(r"(?<!\w)" + re.escape(_normalized(quote)) + r"(?!\w)")
        candidates = [
            seg for seg in transcript.segments
            if abs(seg.start - when) <= 8 and match.search(_normalized(seg.text))
            and not any(a <= seg.start < b for a, b in transcript.missing_ranges)
        ]
        if not candidates:
            review = True
            continue
        turn = min(candidates, key=lambda seg: abs(seg.start - when))
        kind = _line(source.get("kind")).lower()
        role = f"{kind.title()} · " if kind in ("request", "acceptance", "deadline") else ""
        if re.match(r"^(unknown|speaker\b|unidentified|others$)", turn.speaker, re.I):
            review = True
        excerpt = _line(turn.text)
        speaker = _normalized(_line(turn.speaker))
        if owner and owner not in ("unknown", "tbd", "unassigned"):
            if speaker == owner and kind != "request":
                owner_supported = True
            elif owner != "you" and re.search(r"(?<!\w)" + re.escape(owner) + r"(?!\w)", _normalized(excerpt)):
                owner_supported = True
        pos = _normalized(excerpt).find(_normalized(quote))
        start = max(0, pos - 55)
        snippet = ("…" if start else "") + excerpt[start:start + 260]
        if len(excerpt) > start + 260:
            snippet += "…"
        if due and re.search(r"(?<!\w)" + re.escape(due) + r"(?!\w)", _normalized(snippet)):
            deadline_supported = True
        line = f"> **Source** · {role}{format_timestamp(turn.start)} · {_line(turn.speaker)} — {snippet}"
        if line not in lines:
            lines.append(line)
            matched_turns.append((turn.start, excerpt))
    if "task" in item and not owner_supported:
        review = True
    if due and due != "tbd" and not deadline_supported:
        review = True
    if not lines or review:
        lines.append("> **Needs review** · Check the source, speaker or deadline against the recording.")
    return lines, matched_turns


def _entry(value: Any) -> dict:
    return value if isinstance(value, dict) else {"text": _line(value)}


def _shot_time(shot: dict) -> float:
    return float(shot.get("timestamp_seconds") or _seconds(shot.get("timestamp_label")) or 0)


def select_shots(shots: list[dict], limit: int, transcript: TranscriptResult | None = None) -> list[dict]:
    valid = sorted((s for s in shots if s.get("filename") and s.get("path")
                    and Path(s["path"]).is_file()), key=_shot_time)
    if len(valid) <= limit:
        return valid
    priority = [s for s in valid if s.get("kind", "auto") != "auto"]
    if transcript:
        for turn in transcript.segments:
            if VISUAL_CUE.search(turn.text):
                shot = min(valid, key=lambda s: abs(_shot_time(s) - turn.start))
                if abs(_shot_time(shot) - turn.start) <= 10 and shot not in priority:
                    priority.append(shot)
    remaining = [s for s in valid if s not in priority]
    slots = max(0, limit - len(priority))
    if slots:
        # Spread the remaining budget across the meeting.
        priority.extend(remaining[int((i + 0.5) * len(remaining) / slots)] for i in range(slots))
    return sorted(priority[:limit], key=_shot_time)


def render_minutes(transcript: TranscriptResult, data: dict, shots: list[dict]) -> list[str]:
    lines = []
    available = {s["filename"]: s for s in shots if s.get("filename") and s.get("path")
                 and Path(s["path"]).is_file()}
    used = set()

    def image(shot: dict, label: str) -> None:
        name = shot["filename"]
        if name in used:
            return
        used.add(name)
        marker = {"bookmark": "Bookmark", "action": "Action to review", "manual": "Manual capture"}.get(shot.get("kind"))
        if marker and label != marker:
            label = f"{marker} — {label}"
        caption = label.replace("[", "(").replace("]", ")")
        stamp = format_timestamp(round(_shot_time(shot)))
        lines.extend(["", f"![{caption} ({stamp})](../screenshots/{transcript.session_id}/{name})", ""])

    actions = [_entry(a) for a in data.get("action_items") or []]
    personal = [a for a in actions if _line(a.get("owner")).casefold() == "you"]
    for heading, tasks in (("My Action Items", personal),
                           ("Team Action Items", [a for a in actions if a not in personal])):
        if not tasks:
            continue
        lines.extend(["", "## " + heading])
        for item in tasks:
            owner = _line(item.get("owner")) or "Unassigned"
            task = _line(item.get("task") or item.get("text"))
            due = _line(item.get("due")) or "TBD"
            if task:
                lines.append(f"- [ ] **[{owner}]** {task} *(Due: {due})*")
                evidence, turns = _sources({**item, "task": task}, transcript)
                lines.extend(evidence)
                for when, source in turns:
                    if not available:
                        break
                    nearby = min(available.values(), key=lambda s: abs(_shot_time(s) - when))
                    if abs(_shot_time(nearby) - when) <= 8 and (
                        nearby.get("kind") == "action" or VISUAL_CUE.search(source)
                    ):
                        image(nearby, "Nearby capture")
                        break

    for key, heading in (("key_decisions", "Key Decisions"), ("risks", "Risks & Dependencies"),
                         ("open_questions", "Open Questions & Follow-Ups")):
        if data.get(key):
            lines.extend(["", "## " + heading])
            for value in data[key]:
                item = _entry(value)
                message = _line(item.get("text"))
                reason = _line(item.get("reason"))
                if message:
                    lines.append(f"- {message}" + (f" — {reason}" if reason else ""))
                    evidence, _ = _sources(item, transcript)
                    lines.extend(evidence)

    chapters = [_entry(c) for c in data.get("discussion_notes") or []]
    if chapters:
        lines.extend(["", "## Discussion Chapters"])

    def chapter_order(chapter: dict) -> int:
        when = _seconds(chapter.get("timestamp"))
        return when if when is not None else 10**9

    for chapter in sorted(chapters, key=chapter_order):
        when = _seconds(chapter.get("timestamp"))
        if when is not None and when > transcript.duration_seconds + 1:
            when = None
        topic = _line(chapter.get("topic")) or "Discussion"
        stamp = f"[{format_timestamp(when)}] " if when is not None else ""
        lines.append(f"### {stamp}{topic}")
        lines.append(_line(chapter.get("summary") or chapter.get("text")))
        evidence, _ = _sources(chapter, transcript)
        lines.extend(evidence)
        shot = available.get(_line(chapter.get("screenshot_file")))
        if shot:
            detail = _line(chapter.get("visual_context"))
            if detail:
                lines.append(f"> **On screen:** {detail}")
            image(shot, topic)
        elif when is not None and available:
            nearest = min(available.values(), key=lambda s: abs(_shot_time(s) - when))
            if abs(_shot_time(nearest) - when) <= 8:
                image(nearest, "Nearby capture")

    gallery = list(select_shots(shots, 6, transcript))
    for shot in available.values():
        if shot.get("kind", "auto") != "auto" and shot not in gallery:
            gallery.append(shot)
    gallery = sorted((s for s in gallery if s["filename"] not in used), key=_shot_time)
    if gallery:
        lines.extend(["", "## Visual Reference Gallery"])
        for shot in gallery:
            labels = {"manual": "Manual capture", "bookmark": "Bookmark", "action": "Action to review"}
            image(shot, labels.get(shot.get("kind"), "Screen capture"))
    return lines
