"""Unit tests for Meeting Notetaker core pipeline (no live mic/network required)."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from meeting_notetaker.config import AppConfig
from meeting_notetaker.recorder import _downsample_to_mono_int16
from meeting_notetaker.summarizer import generate_markdown_notes
from meeting_notetaker.transcriber import (
    TranscriptResult,
    TranscriptSegment,
    _detect_speech_chunks_energy,
    _merge_segments,
)


class TestMeetingNotetaker(unittest.TestCase):
    def test_downsample_48k_stereo_to_16k_mono(self) -> None:
        sr = 48000
        duration = 0.5
        t = np.arange(int(sr * duration)) / sr
        tone = (np.sin(2 * math.pi * 440 * t) * 16000).astype(np.int16)
        stereo = np.column_stack([tone, tone]).ravel()
        out = _downsample_to_mono_int16(stereo.tobytes(), channels=2, src_rate=48000, dst_rate=16000)
        self.assertEqual(out.dtype, np.int16)
        self.assertEqual(out.size, 8000)

    def test_energy_vad_detects_speech_bursts(self) -> None:
        sr = 16000
        long_silence = np.zeros(sr * 4, dtype=np.float32)
        t = np.arange(sr) / sr
        burst = (np.sin(2 * math.pi * 300 * t) * 0.2).astype(np.float32)
        audio = np.concatenate([long_silence, burst, long_silence, burst, long_silence])
        spans = _detect_speech_chunks_energy(audio, sr)
        self.assertEqual(len(spans), 2)
        self.assertAlmostEqual(spans[0][0] / sr, 4.0, delta=0.5)
        self.assertAlmostEqual(spans[1][0] / sr, 9.0, delta=0.5)

        # Short 1.5s pauses should batch into one GPU-friendly chunk instead of splitting
        short_silence = np.zeros(int(sr * 1.5), dtype=np.float32)
        batched_audio = np.concatenate([long_silence, burst, short_silence, burst, long_silence])
        batched_spans = _detect_speech_chunks_energy(batched_audio, sr)
        self.assertEqual(len(batched_spans), 1)

    def test_merge_segments_coalesces_same_speaker(self) -> None:
        segs = [
            TranscriptSegment(start=0.0, end=2.0, speaker="Others", text="Hello team."),
            TranscriptSegment(start=2.5, end=4.0, speaker="Others", text="Let's start."),
            TranscriptSegment(start=4.2, end=6.0, speaker="You", text="Sounds good!"),
        ]
        merged = _merge_segments(segs)
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0].speaker, "Others")
        self.assertEqual(merged[0].text, "Hello team. Let's start.")
        self.assertEqual(merged[1].speaker, "You")

    def test_generate_markdown_notes_extracts_actions_decisions_questions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = AppConfig(
                root_dir=root,
                recordings_dir=root / "recordings",
                transcripts_dir=root / "transcripts",
                notes_dir=root / "notes",
            )
            cfg.ensure_dirs()
            tr = TranscriptResult(
                session_id="2026-12-12_17-00-00_test-sync",
                title="Test Sync",
                platform="teams",
                started_at="2026-12-12T17:00:00+02:00",
                duration_seconds=95.0,
                language="en",
                model="distil-small.en",
                device_used="cuda",
                segments=[
                    TranscriptSegment(0.0, 4.0, "Others", "We decided to launch the beta on Monday."),
                    TranscriptSegment(4.5, 9.0, "You", "I'll send the updated checklist by Friday. Does anyone have blockers?"),
                ],
                json_path=cfg.transcripts_dir / "test.json",
                txt_path=cfg.transcripts_dir / "test.txt",
            )
            note_path = generate_markdown_notes(tr, use_ollama=False, config=cfg)
            content = note_path.read_text(encoding="utf-8")
            self.assertIn("# Test Sync", content)
            self.assertIn("launch the beta on Monday", content)
            self.assertIn("**[You]**", content)
            self.assertIn("Does anyone have blockers?", content)
            self.assertIn("## Full Transcript", content)

    def test_tray_icon_rendering(self) -> None:
        from meeting_notetaker.tray import _make_icon_image

        for state in ("idle", "recording", "processing"):
            img = _make_icon_image(state)
            self.assertEqual(img.size, (64, 64))
            self.assertEqual(img.mode, "RGBA")

    def test_pythonw_logger_stream_isatty(self) -> None:
        from meeting_notetaker.tray import _LoggerStream

        stream = _LoggerStream(20)
        self.assertFalse(stream.isatty())
        self.assertEqual(stream.write("hello\n"), 6)
        stream.flush()

    def test_dotenv_parsing_ignores_placeholder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text(
                "# comment\nGEMINI_API_KEY=PASTE_YOUR_GEMINI_API_KEY_HERE\n",
                encoding="utf-8",
            )
            cfg = AppConfig(env_file=env_path)
            # Placeholder must not be treated as a real key (unless OS env sets one)
            import os

            if not os.environ.get("GEMINI_API_KEY"):
                self.assertIsNone(cfg.get_gemini_api_key())
            env_path.write_text('GEMINI_API_KEY="AIzaTest123"\n', encoding="utf-8")
            if not os.environ.get("GEMINI_API_KEY"):
                self.assertEqual(cfg.get_gemini_api_key(), "AIzaTest123")

    def test_screen_change_detection_math(self) -> None:
        from meeting_notetaker.screen_capture import compute_frame_diff

        a = np.zeros((36, 64), dtype=np.float32)
        b = np.zeros((36, 64), dtype=np.float32)
        self.assertEqual(compute_frame_diff(a, b), 0.0)
        b[:, :32] = 255.0
        self.assertAlmostEqual(compute_frame_diff(a, b), 0.5, delta=0.01)

    def test_mp3_encoding_and_gemini_markdown_rendering(self) -> None:
        from PIL import Image
        from meeting_notetaker.gemini_client import (
            GeminiMeetingAnalysis,
            encode_session_mp3,
        )
        from meeting_notetaker.summarizer import generate_markdown_from_gemini

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = AppConfig(
                root_dir=root,
                recordings_dir=root / "recordings",
                screenshots_dir=root / "screenshots",
                transcripts_dir=root / "transcripts",
                notes_dir=root / "notes",
                models_dir=root / "models",
                logs_dir=root / "logs",
            )
            cfg.ensure_dirs()

            # Write 1s WAV and encode to MP3
            wav_path = cfg.recordings_dir / "s1_others.wav"
            t = np.arange(16000) / 16000.0
            pcm = (np.sin(2 * math.pi * 440 * t) * 12000).astype(np.int16)
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(pcm.tobytes())

            mp3_path, dur = encode_session_mp3(wav_path, None, cfg.recordings_dir / "s1.mp3")
            self.assertTrue(mp3_path.exists())
            self.assertGreater(mp3_path.stat().st_size, 500)
            self.assertAlmostEqual(dur, 1.0, delta=0.1)

            # Create sample screenshot & session meta
            session_id = "2026-12-12_23-00-00_meeting"
            shot_dir = cfg.screenshots_dir / session_id
            shot_dir.mkdir(parents=True, exist_ok=True)
            shot_path = shot_dir / "00m10s.jpg"
            Image.new("RGB", (320, 180), color=(40, 80, 160)).save(shot_path)

            meta_path = cfg.recordings_dir / f"{session_id}_meta.json"
            meta_path.write_text(
                json.dumps(
                    {
                        "session_id": session_id,
                        "title": "Meeting",
                        "platform": "teams",
                        "started_at": "2026-12-12T23:00:00+02:00",
                        "duration_seconds": 120.0,
                        "screenshots": [
                            {
                                "timestamp_seconds": 10.0,
                                "timestamp_label": "00:10",
                                "filename": "00m10s.jpg",
                                "path": str(shot_path),
                                "window_title": "Microsoft Teams",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            tr = TranscriptResult(
                session_id=session_id,
                title="Building 2C Plan Review",
                platform="teams",
                started_at="2026-12-12T23:00:00+02:00",
                duration_seconds=120.0,
                language="en",
                model="gemini:gemini-2.5-flash",
                device_used="cloud-api",
                segments=[
                    TranscriptSegment(0.0, 12.0, "You", "Let's review Building 2C option A."),
                    TranscriptSegment(12.0, 22.0, "George", "Looks good, I'll update the schedule by Monday."),
                ],
                json_path=cfg.transcripts_dir / f"{session_id}.json",
                txt_path=cfg.transcripts_dir / f"{session_id}.txt",
            )
            analysis = GeminiMeetingAnalysis(
                suggested_title="Building 2C Plan Review",
                executive_summary="Reviewed Option A for Building 2C and aligned on schedule update.",
                participants=[
                    {"speaker_label": "You", "identified_as": "You", "evidence": "Local mic"},
                    {"speaker_label": "George", "identified_as": "George", "evidence": "Teams tile"},
                ],
                key_decisions=["Approved Option A for Building 2C."],
                action_items=[{"owner": "George", "task": "Update schedule", "due": "Monday"}],
                discussion_notes=[
                    {
                        "topic": "Building 2C Floor Plan",
                        "timestamp": "00:10",
                        "summary": "Reviewed floor plan layout for Option A.",
                        "screenshot_file": "00m10s.jpg",
                        "visual_context": "Architectural plan showing Building 2C Option A.",
                    }
                ],
                open_questions=[],
                transcript=tr,
                model_used="gemini-2.5-flash",
            )
            note_path = generate_markdown_from_gemini(analysis, meta_path, config=cfg)
            self.assertEqual(note_path.name, "2026-12-12_23-00-00_building-2c-plan-review.md")
            md = note_path.read_text(encoding="utf-8")
            self.assertIn("![Building 2C Floor Plan (00:10)](../screenshots/2026-12-12_23-00-00_meeting/00m10s.jpg)", md)
            self.assertIn("**[George]** Update schedule *(Due: Monday)*", md)
            self.assertIn("Architectural plan showing Building 2C Option A.", md)

    def test_notion_block_builder_and_properties(self) -> None:
        from meeting_notetaker.notion_sync import (
            _build_database_properties,
            _normalize_notion_id,
            build_notion_blocks_from_markdown,
        )

        self.assertEqual(
            _normalize_notion_id("https://app.notion.com/p/11111111222233334444555555555555"),
            "11111111-2222-3333-4444-555555555555",
        )

        with tempfile.TemporaryDirectory() as tmp:
            sample_note = Path(tmp) / "sample_meeting.md"
            sample_note.write_text(
                """---
title: "Sample Plan Review"
date: 2026-12-12
platform: teams
duration_seconds: 122.0
session_id: sample_session
---

# Sample Plan Review

## Executive Summary
Reviewed the mechanical plan and aligned on next steps.

## Participants & Identified Speakers
- **Alex Morgan** (Lead Engineer) — Spoken intro
- **You** (Recorder) — Local mic

## Action Items
- [ ] **[You]** Resolve duct clash in Corridor 233 *(Due: TBD)*

## Discussion Notes & Visual Context
### [01:14] Corridor 233 Clash
Reviewed Level 2 drawing.
> **On screen:** Level 2 Mechanical Floor Plan.

## Full Speaker-Attributed Transcript
<details>
<summary>Click to expand</summary>

```text
[00:00] Alex Morgan: Let's review Corridor 233.
[00:15] You: I'll resolve the duct clash.
```

</details>
""",
                encoding="utf-8",
            )
            meta, blocks, uploaded = build_notion_blocks_from_markdown(
                sample_note, api_key=None, upload_images=False
            )
            self.assertEqual(uploaded, 0)
            self.assertEqual(meta["platform"], "Microsoft Teams")
            self.assertEqual(meta["action_items_count"], 1)
            self.assertIn("Alex Morgan", meta["participants"])
            block_types = [b["type"] for b in blocks]
            self.assertIn("callout", block_types)
            self.assertIn("to_do", block_types)
            self.assertIn("quote", block_types)
            self.assertIn("toggle", block_types)

            fake_schema = {
                "Meeting": {"type": "title"},
                "Date": {"type": "date"},
                "Platform": {"type": "select"},
                "Duration": {"type": "rich_text"},
                "Participants": {"type": "rich_text"},
                "Action Items": {"type": "number"},
            }
            props = _build_database_properties(fake_schema, meta)
            self.assertEqual(props["Platform"]["select"]["name"], "Microsoft Teams")
            self.assertEqual(props["Action Items"]["number"], 1)

    def test_async_aligned_track_writer_and_stereo_mp3_archive(self) -> None:
        import time
        from meeting_notetaker.gemini_client import (
            _load_session_tracks_16k,
            archive_session_wavs,
        )
        from meeting_notetaker.recorder import _AlignedTrackWriter

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            others_wav = root / "s1_others.wav"
            you_wav = root / "s1_you.wav"
            t0 = time.monotonic()

            w1 = _AlignedTrackWriter(others_wav, src_rate=48000, src_channels=2, dst_rate=16000, start_monotonic=t0)
            w2 = _AlignedTrackWriter(you_wav, src_rate=16000, src_channels=1, dst_rate=16000, start_monotonic=t0)

            t = np.arange(48000) / 48000.0
            stereo_48k = np.column_stack(
                [(np.sin(2 * math.pi * 440 * t) * 14000).astype(np.int16)] * 2
            ).ravel()
            mono_16k = (np.sin(2 * math.pi * 660 * (np.arange(16000) / 16000.0)) * 12000).astype(np.int16)

            w1.enqueue_chunk(stereo_48k.tobytes())
            w2.enqueue_chunk(mono_16k.tobytes())
            w1.close()
            w2.close()

            self.assertGreater(others_wav.stat().st_size, 32000)
            self.assertGreater(you_wav.stat().st_size, 32000)

            meta_path = root / "s1_meta.json"
            meta_path.write_text(
                json.dumps(
                    {
                        "session_id": "s1",
                        "others_wav": str(others_wav),
                        "you_wav": str(you_wav),
                    }
                ),
                encoding="utf-8",
            )

            arch = archive_session_wavs(meta_path)
            self.assertIsNotNone(arch)
            assert arch is not None
            self.assertTrue(arch.exists())
            self.assertFalse(others_wav.exists())
            self.assertFalse(you_wav.exists())

            reloaded_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            others_arr, you_arr = _load_session_tracks_16k(reloaded_meta)
            self.assertIsNotNone(others_arr)
            self.assertIsNotNone(you_arr)
            assert others_arr is not None and you_arr is not None
            self.assertGreater(others_arr.size, 15000)
            self.assertGreater(you_arr.size, 15000)

    def test_egyptian_arabic_utf8_markdown_and_notion_blocks(self) -> None:
        from meeting_notetaker.gemini_client import GeminiMeetingAnalysis
        from meeting_notetaker.notion_sync import build_notion_blocks_from_markdown
        from meeting_notetaker.summarizer import generate_markdown_from_gemini

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = AppConfig(
                root_dir=root,
                recordings_dir=root / "recordings",
                screenshots_dir=root / "screenshots",
                transcripts_dir=root / "transcripts",
                notes_dir=root / "notes",
                models_dir=root / "models",
                logs_dir=root / "logs",
            )
            cfg.ensure_dirs()
            sid = "2026-12-14_16-00-00_meeting"
            meta_path = cfg.recordings_dir / f"{sid}_meta.json"
            meta_path.write_text(
                json.dumps({"session_id": sid, "title": "Meeting", "platform": "teams", "screenshots": []}),
                encoding="utf-8",
            )
            tr = TranscriptResult(
                session_id=sid,
                title="Level 2 Mechanical Clash Review",
                platform="teams",
                started_at="2026-12-14T16:00:00+02:00",
                duration_seconds=90.0,
                language="Mixed (Egyptian Arabic & English)",
                model="gemini:gemini-3.5-flash",
                device_used="cloud-api",
                segments=[
                    TranscriptSegment(0.0, 8.0, "You", "عندنا clash بين الـ duct والـ pipe في Corridor 233 على sheet M102."),
                    TranscriptSegment(8.5, 16.0, "Ahmed", "تمام، هعدّل المسار وأبعت الـ updated model يوم الخميس."),
                ],
                json_path=cfg.transcripts_dir / f"{sid}.json",
                txt_path=cfg.transcripts_dir / f"{sid}.txt",
            )
            analysis = GeminiMeetingAnalysis(
                suggested_title="Level 2 Mechanical Clash Review",
                executive_summary="Reviewed the duct and pipe clash in Corridor 233; Ahmed will update the routing by Thursday.",
                participants=[{"speaker_label": "Ahmed", "identified_as": "Ahmed", "evidence": "Spoken"}],
                key_decisions=["Reroute piping in Corridor 233 on Sheet M102."],
                action_items=[{"owner": "Ahmed", "task": "Send updated model with resolved clash", "due": "Thursday"}],
                discussion_notes=[],
                open_questions=[],
                transcript=tr,
                model_used="gemini-3.5-flash",
            )
            note_path = generate_markdown_from_gemini(analysis, meta_path, config=cfg)
            md = note_path.read_text(encoding="utf-8")
            self.assertIn("language: Mixed (Egyptian Arabic & English)", md)
            self.assertIn("عندنا clash بين الـ duct والـ pipe في Corridor 233", md)

            meta, blocks, _ = build_notion_blocks_from_markdown(note_path, api_key=None, upload_images=False)
            self.assertEqual(meta["title"], "Level 2 Mechanical Clash Review")
            toggles = [b for b in blocks if b["type"] == "toggle"]
            self.assertEqual(len(toggles), 1)
            toggle_text = toggles[0]["toggle"]["children"][0]["code"]["rich_text"][0]["text"]["content"]
            self.assertIn("هعدّل المسار", toggle_text)


if __name__ == "__main__":
    unittest.main()
