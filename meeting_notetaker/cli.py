"""Command-line interface for Meeting Notetaker."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from .audio_devices import list_audio_devices
from .capture_area import enable_dpi_awareness
from .config import DEFAULT_CONFIG
from .gemini_client import GEMINI_API_BASE
from .notion_sync import check_notion_connection, sync_markdown_note_to_notion
from .recorder import record_meeting
from .summarizer import generate_markdown_notes, process_recording_session
from .transcriber import load_transcript_json, transcribe_audio_file


def _cmd_devices(_args: argparse.Namespace) -> int:
    loopbacks, mics = list_audio_devices()
    print("=== Meeting Audio (WASAPI Loopback Output Devices) ===")
    if not loopbacks:
        print("  (None found)")
    for dev in loopbacks:
        tag = " [DEFAULT]" if dev.is_default else ""
        print(
            f"  [{dev.index:2d}] {dev.name} ({dev.sample_rate} Hz, {dev.channels} ch){tag}"
        )

    print("\n=== Microphones (WASAPI Input Devices) ===")
    if not mics:
        print("  (None found)")
    for dev in mics:
        tag = " [DEFAULT]" if dev.is_default else ""
        print(
            f"  [{dev.index:2d}] {dev.name} ({dev.sample_rate} Hz, {dev.channels} ch){tag}"
        )
    return 0


def _cmd_check_api(_args: argparse.Namespace) -> int:
    key = DEFAULT_CONFIG.get_gemini_api_key()
    model = DEFAULT_CONFIG.get_gemini_model()
    if not key:
        print("GEMINI_API_KEY is NOT set yet.")
        print(f"Open {DEFAULT_CONFIG.env_file} and paste your key from https://aistudio.google.com/apikey")
        return 1

    url = f"{GEMINI_API_BASE}/v1beta/models/{urllib.parse.quote(model)}:generateContent"
    body = json.dumps({"contents": [{"parts": [{"text": "Reply with OK"}]}]}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": key,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            json.loads(resp.read().decode("utf-8"))
        print(f"Gemini API key is VALID! Live test succeeded with model: {model}")
        return 0
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")
        print(f"Gemini API rejected the key/model (HTTP {exc.code}): {body[:300]}")
        return 1
    except Exception as exc:
        print(f"Could not reach Gemini API: {exc}")
        return 1


def _cmd_check_notion(_args: argparse.Namespace) -> int:
    ok, message = check_notion_connection(DEFAULT_CONFIG)
    print(message)
    return 0 if ok else 1


def _cmd_sync_notion(args: argparse.Namespace) -> int:
    note_path = Path(args.note_md)
    if not note_path.exists():
        print(f"Note file not found: {note_path}")
        return 1
    res = sync_markdown_note_to_notion(note_path, config=DEFAULT_CONFIG)
    print(f"Notion page URL: {res.url}")
    return 0


def _cmd_record(args: argparse.Namespace) -> int:
    if not args.no_screen:
        enable_dpi_awareness()
    session = record_meeting(
        title=args.title,
        platform=args.platform,
        duration_seconds=args.duration,
        loopback_index=args.loopback_device,
        mic_index=args.mic_device,
        capture_mic=not args.no_mic,
        capture_screen=not args.no_screen,
        config=DEFAULT_CONFIG,
        show_meter=not args.no_meter,
    )

    if args.no_transcribe:
        print(
            "Skipped processing. Run later with:\n"
            f'  python -m meeting_notetaker transcribe "{session.meta_path}"'
        )
        return 0

    note_path = process_recording_session(
        session.meta_path,
        use_gemini=not args.no_gemini,
        gemini_model=args.gemini_model,
        use_ollama=not args.no_ollama,
        ollama_model=args.ollama_model,
        whisper_model=args.model,
        whisper_device=args.device,
        archive_audio=not args.keep_wav,
        config=DEFAULT_CONFIG,
    )
    if json.loads(session.meta_path.read_text(encoding="utf-8")).get("transcript_retry"):
        print(f"Retry missing intervals with: python -m meeting_notetaker transcribe \"{session.meta_path}\"")
        return 1
    if not args.no_notion and DEFAULT_CONFIG.get_notion_api_key():
        try:
            sync_markdown_note_to_notion(note_path, config=DEFAULT_CONFIG)
        except Exception as exc:
            print(f"Note saved locally, but Notion sync failed: {exc}")
    return 0


def _cmd_transcribe(args: argparse.Namespace) -> int:
    target = Path(args.path)
    if target.name.endswith("_meta.json"):
        process_recording_session(
            target,
            use_gemini=not args.no_gemini,
            gemini_model=args.gemini_model,
            use_ollama=not args.no_ollama,
            ollama_model=args.ollama_model,
            whisper_model=args.model,
            whisper_device=args.device,
            archive_audio=not args.keep_wav,
            config=DEFAULT_CONFIG,
        )
        return 0

    transcript = transcribe_audio_file(
        target,
        title=args.title,
        platform=args.platform,
        model_name=args.model,
        device=args.device,
        config=DEFAULT_CONFIG,
    )

    if not args.no_notes:
        generate_markdown_notes(
            transcript,
            use_ollama=not args.no_ollama,
            ollama_model=args.ollama_model,
            config=DEFAULT_CONFIG,
        )
    return 0


def _cmd_summarize(args: argparse.Namespace) -> int:
    transcript = load_transcript_json(Path(args.transcript_json))
    generate_markdown_notes(
        transcript,
        use_ollama=not args.no_ollama,
        ollama_model=args.ollama_model,
        config=DEFAULT_CONFIG,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="meeting-notetaker",
        description="Local Windows meeting recorder + screenshot capture + Gemini multimodal & Whisper note generator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_dev = sub.add_parser("devices", help="List available Windows loopback speakers and microphones.")
    p_dev.set_defaults(func=_cmd_devices)

    p_chk = sub.add_parser("check-api", help="Verify your GEMINI_API_KEY in .env works.")
    p_chk.set_defaults(func=_cmd_check_api)

    p_nchk = sub.add_parser("check-notion", help="Verify your NOTION_API_KEY and Meeting Notes database access.")
    p_nchk.set_defaults(func=_cmd_check_notion)

    p_nsync = sub.add_parser("sync-notion", help="Upload a local Markdown meeting note (and its screenshots) to Notion.")
    p_nsync.add_argument("note_md", help="Path to notes/<meeting>.md.")
    p_nsync.set_defaults(func=_cmd_sync_notion)

    p_rec = sub.add_parser("record", help="Record a live meeting (audio + screen slides) and generate Markdown notes.")
    p_rec.add_argument("--title", default="Meeting", help="Meeting title (used in filename & note heading).")
    p_rec.add_argument(
        "--platform",
        default="teams-or-meet",
        choices=["teams", "google-meet", "teams-or-meet", "other"],
        help="Meeting platform label.",
    )
    p_rec.add_argument("--duration", type=float, default=None, help="Optional auto-stop duration in seconds.")
    p_rec.add_argument("--loopback-device", type=int, default=None, help="Override WASAPI loopback device index.")
    p_rec.add_argument("--mic-device", type=int, default=None, help="Override microphone device index.")
    p_rec.add_argument("--no-mic", action="store_true", help="Record system/meeting audio only (no microphone).")
    p_rec.add_argument("--no-screen", action="store_true", help="Disable automatic screen slide capture.")
    p_rec.add_argument("--no-meter", action="store_true", help="Disable live terminal audio meter.")
    p_rec.add_argument("--no-transcribe", action="store_true", help="Only record files; skip AI processing.")
    p_rec.add_argument("--no-gemini", action="store_true", help="Skip Gemini API and force local Whisper.")
    p_rec.add_argument("--no-notion", action="store_true", help="Skip automatic Notion sync.")
    p_rec.add_argument("--keep-wav", action="store_true", help="Keep uncompressed WAV files instead of archiving to MP3.")
    p_rec.add_argument("--gemini-model", default=None, help="Gemini model name (default: gemini-3.5-flash).")
    p_rec.add_argument("--model", default=None, help="Fallback Whisper model name.")
    p_rec.add_argument("--device", default=None, choices=["auto", "cuda", "cpu"], help="Fallback Whisper device.")
    p_rec.add_argument("--no-ollama", action="store_true", help="Skip local Ollama fallback.")
    p_rec.add_argument("--ollama-model", default=None, help="Local Ollama model name.")
    p_rec.set_defaults(func=_cmd_record)

    p_tr = sub.add_parser("transcribe", help="Process a recorded session (*_meta.json) or standalone audio/video file.")
    p_tr.add_argument("path", help="Path to *_meta.json or an audio/video file (.wav, .mp3, .m4a, .mp4).")
    p_tr.add_argument("--title", default=None, help="Optional meeting title (for standalone files).")
    p_tr.add_argument("--platform", default="file", help="Platform label.")
    p_tr.add_argument("--no-gemini", action="store_true", help="Skip Gemini API and force local Whisper.")
    p_tr.add_argument("--keep-wav", action="store_true", help="Keep uncompressed WAV files instead of archiving to MP3.")
    p_tr.add_argument("--gemini-model", default=None, help="Gemini model name (default: gemini-3.5-flash).")
    p_tr.add_argument("--model", default=None, help="Fallback Whisper model name.")
    p_tr.add_argument("--device", default=None, choices=["auto", "cuda", "cpu"], help="Fallback Whisper device.")
    p_tr.add_argument("--no-notes", action="store_true", help="Only generate transcript JSON/TXT.")
    p_tr.add_argument("--no-ollama", action="store_true", help="Skip local Ollama fallback.")
    p_tr.add_argument("--ollama-model", default=None, help="Local Ollama model name.")
    p_tr.set_defaults(func=_cmd_transcribe)

    p_sum = sub.add_parser("summarize", help="Re-generate Markdown notes from an existing transcript JSON.")
    p_sum.add_argument("transcript_json", help="Path to transcripts/<session>.json.")
    p_sum.add_argument("--no-ollama", action="store_true", help="Skip local Ollama fallback.")
    p_sum.add_argument("--ollama-model", default=None, help="Local Ollama model name.")
    p_sum.set_defaults(func=_cmd_summarize)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
