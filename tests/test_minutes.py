"""Offline integration checks for capture, evidence and Notion publication."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from meeting_notetaker import gemini_client as gemini
from meeting_notetaker import notion_sync as notion
from meeting_notetaker import screen_capture as capture
from meeting_notetaker import tray
from meeting_notetaker.capture_area import CaptureArea
from meeting_notetaker.config import AppConfig
from meeting_notetaker.minutes import render_minutes, select_shots
from meeting_notetaker.summarizer import generate_markdown_from_gemini
from meeting_notetaker.transcriber import TranscriptResult, TranscriptSegment


class TestMinutes(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.cfg = AppConfig(
            root_dir=root, env_file=root / ".env", notes_dir=root / "notes",
            screenshots_dir=root / "screenshots", transcripts_dir=root / "transcripts",
            recordings_dir=root / "recordings", logs_dir=root / "logs", models_dir=root / "models",
        )
        self.cfg.ensure_dirs()
        self.shots = self.cfg.screenshots_dir / "demo"
        self.shots.mkdir()
        self.tr = TranscriptResult(
            "demo", "Meeting", "teams", "2026-12-16T10:00:00+02:00", 150, "en",
            "gemini:mock", "cloud-api", [
                TranscriptSegment(5, 8, "Alice", "Look here. Can you upload the scan?"),
                TranscriptSegment(16, 18, "You", "I'll upload it."),
                TranscriptSegment(26, 29, "Speaker 1", "We need it by Friday."),
            ], self.cfg.transcripts_dir / "demo.json", self.cfg.transcripts_dir / "demo.txt",
        )
        self.item = {
            "task": "Upload the scan", "owner": "You", "due": "Friday",
            "sources": [
                {"kind": "request", "timestamp": "00:05", "quote": "Can you upload the scan?"},
                {"kind": "acceptance", "timestamp": "00:17", "quote": "I'll upload it."},
                {"kind": "deadline", "timestamp": "00:26", "quote": "by Friday"},
            ],
        }

    def test_capture_monitor_stability_local_change_duplicates_manual_and_pause(self):
        display = {"external": (-1920, 0, 0, 1080)}
        self.enterContext(patch.object(capture, "monitors", return_value=display))
        self.enterContext(patch.object(capture, "_get_foreground_window_title", return_value="Presentation"))
        blank = Image.new("RGB", (1700, 900), "white")
        drawing = blank.copy()
        ImageDraw.Draw(drawing).rectangle((300, 300, 400, 400), fill="black")
        grab = self.enterContext(patch.object(capture.ImageGrab, "grab", return_value=blank))
        mon = capture.ScreenCaptureMonitor(
            self.shots, 0, min_gap_seconds=0, area=CaptureArea("external", (50, 50, 1750, 950))
        )
        self.assertIsNone(mon.capture_now(False))
        first = mon.capture_now(False)
        grab.assert_called_with(bbox=(-1870, 50, -170, 950), all_screens=True)
        with Image.open(first.path) as saved:
            self.assertEqual(saved.size, (1700, 900))
        grab.return_value = drawing
        self.assertIsNone(mon.capture_now(False))
        self.assertIsNotNone(mon.capture_now(False))
        grab.return_value = blank
        self.assertIsNone(mon.capture_now(False))
        self.assertIsNone(mon.capture_now(False))
        self.assertEqual(mon.capture_now(kind="bookmark").kind, "bookmark")
        mon.set_paused(True)
        grab.reset_mock()
        self.assertIsNone(mon.capture_now())
        grab.assert_not_called()
        mon.set_paused(False)
        display.clear()
        with self.assertLogs(level="WARNING"):
            self.assertIsNone(mon.capture_now())
        self.assertTrue(mon.paused)
        grab.assert_not_called()

    def test_tray_persists_monitor_relative_region(self):
        with patch.object(tray, "DEFAULT_CONFIG", self.cfg), patch.object(tray.pystray, "Icon"), \
                patch.object(tray, "monitors", return_value={"main": (0, 0, 1920, 1080)}), \
                patch.object(tray, "choose_region", return_value=(60, 10, 1600, 900)):
            app = tray.MeetingTrayApp()
            self.assertEqual(app.capture_area, CaptureArea())
            item = next(item for item in app._area_items() if "region" in item.text)
            item(app.icon)
            self.assertEqual(tray.MeetingTrayApp().capture_area, CaptureArea("main", (60, 10, 1600, 900)))

    def test_manual_and_visual_cues_survive_image_budget(self):
        shots = []
        for i in range(30):
            path = self.shots / f"{i}.jpg"
            Image.new("RGB", (32, 32)).save(path)
            shots.append({"path": str(path), "filename": path.name, "timestamp_seconds": i})
        shots[17]["kind"] = "action"
        self.assertEqual(select_shots(shots, 2, self.tr), [shots[5], shots[17]])
        self.assertIn(shots[17], gemini._sample_screenshots(shots))
        parts = []
        gemini._append_screenshot_parts(parts, [shots[17]])
        self.assertIn("action", parts[0]["text"])
        self.assertEqual(parts[1]["inline_data"]["mime_type"], "image/jpeg")

    def test_bad_quotes_times_and_gaps_need_review(self):
        self.tr.missing_ranges = [(14, 20)]
        self.item["sources"][0]["quote"] = "approved without review"
        self.item["sources"][2]["timestamp"] = "92:78"
        md = "\n".join(render_minutes(self.tr, {"action_items": [self.item]}, []))
        self.assertNotIn("**Source**", md)
        self.assertNotIn("approved without review", md)
        self.assertIn("Needs review", md)

    def test_evidence_to_notion_with_real_markdown_and_simulated_upload(self):
        shot = self.shots / "00m05s.jpg"
        Image.new("RGB", (32, 32)).save(shot)
        meta = self.cfg.recordings_dir / "demo_meta.json"
        meta.write_text(json.dumps({"screenshots": [
            {"filename": shot.name, "path": str(shot), "timestamp_seconds": 5}
        ]}))
        analysis = gemini.GeminiMeetingAnalysis(
            "Coordination", "Upload requested.", [], [], [self.item],
            [{"topic": "Scan", "timestamp": "00:05", "summary": "Scan upload",
              "screenshot_file": shot.name, "sources": self.item["sources"][:1]}],
            [], self.tr, "mock", risks=[{"text": "Access pending", "review": True}],
        )
        note = generate_markdown_from_gemini(analysis, meta, config=self.cfg)
        md = note.read_text(encoding="utf-8")
        self.assertIn("My Action Items", md)
        self.assertIn("Acceptance · 00:16 · You", md)
        self.assertIn("Deadline · 00:26 · Speaker 1", md)
        self.assertIn("Needs review", md)
        self.assertEqual(md.count("!["), 1)
        with patch.object(notion, "_upload_image_to_notion", return_value="upload") as upload:
            info, blocks, images = notion.build_notion_blocks_from_markdown(note, "fake", client=Mock())
        upload.assert_called_once()
        self.assertEqual(images, 1)
        self.assertEqual(info["action_items_count"], 1)
        self.assertIn("table_of_contents", [b["type"] for b in blocks])
        evidence = [b for b in blocks if b["type"] == "toggle" and
                    b["toggle"]["rich_text"][0]["text"]["content"] == "Transcript evidence"]
        self.assertEqual(len(evidence[0]["toggle"]["children"]), 3)

    def test_no_truncation_of_long_partial_transcript(self):
        note = self.cfg.notes_dir / "long.md"
        body = ("a" * 1700 + "\n") * 112 + "final"
        note.write_text(f"## Partial Transcript\n```text\n{body}\n```\n")
        _, blocks, _ = notion.build_notion_blocks_from_markdown(note, upload_images=False)
        self.assertGreater(len(blocks), 2)
        restored = ""
        for block in blocks:
            toggle = block["toggle"]
            self.assertIn("Partial", toggle["rich_text"][0]["text"]["content"])
            restored += "".join(child["code"]["rich_text"][0]["text"]["content"] for child in toggle["children"])
        self.assertEqual(body, restored)

    def test_failed_append_resumes_without_duplicate_page(self):
        note = self.cfg.notes_dir / "long.md"
        note.write_text("---\ntitle: Test\n---\n" + "- Item\n" * 105)
        self.enterContext(patch.object(AppConfig, "get_notion_api_key", return_value="fake"))
        self.enterContext(patch.object(AppConfig, "get_notion_database_id", return_value="db"))
        self.enterContext(patch.object(AppConfig, "get_notion_parent_page_id", return_value=None))
        self.enterContext(patch.object(notion.httpx, "Client"))
        calls = []

        def request(client, method, url, **kwargs):
            calls.append(method)
            response = Mock(status_code=200)
            response.json.return_value = {"id": "page", "url": "https://example.com/page"}
            if method == "PATCH" and calls.count("PATCH") == 1:
                response.status_code = 400
            return response

        with patch.object(notion, "_request_with_retry", side_effect=request):
            with self.assertRaisesRegex(RuntimeError, "incomplete"):
                notion.sync_markdown_note_to_notion(note, self.cfg)
            self.assertNotIn("notion_url:", note.read_text())
            original = note.read_text()
            for _ in range(2):
                note.write_text(original)  # Regenerated local note without a Notion link.
                self.assertEqual(notion.sync_markdown_note_to_notion(note, self.cfg).page_id, "page")
                self.assertIn("notion_url: https://example.com/page", note.read_text())
        self.assertEqual(calls.count("POST"), 1)
        self.assertEqual(calls.count("PATCH"), 2)


    def test_assignment_and_date_must_have_support_in_speech(self):
        self.item["sources"] = self.item["sources"][:2]
        self.item["due"] = "TBD"

        def render():
            return "\n".join(render_minutes(self.tr, {"action_items": [self.item]}, []))

        self.assertNotIn("Needs review", render())
        self.item["due"] = "00:16"  # In the timestamp, never in speech.
        self.assertIn("Needs review", render())
        self.item["due"] = "TBD"
        self.item["sources"].pop()  # A request alone cannot identify "You".
        self.assertIn("Needs review", render())
        self.item["owner"] = "George"
        self.assertIn("Needs review", render())

    def test_write_retries_only_confirmed_rate_limit(self):
        client = Mock()
        rejected = Mock(status_code=429, headers={"retry-after": "2"})
        ok = Mock(status_code=200)
        client.request.side_effect = [rejected, ok]
        with patch.object(notion.time, "sleep") as sleep:
            self.assertIs(notion._request_with_retry(client, "PATCH", "mock", rate_limit_only=True), ok)
            sleep.assert_called_once_with(2.0)
        client.reset_mock()
        client.request.side_effect = [notion.httpx.ReadTimeout("lost response"), ok]
        with self.assertRaises(notion.httpx.ReadTimeout):
            notion._request_with_retry(client, "POST", "mock", rate_limit_only=True)
        self.assertEqual(client.request.call_count, 1)

    def test_tray_pause_blocks_manual_hotkeys_until_resumed(self):
        with patch.object(tray, "DEFAULT_CONFIG", self.cfg), patch.object(tray.pystray, "Icon"), \
                patch.object(tray, "monitors", return_value={"main": (0, 0, 1920, 1080)}):
            app = tray.MeetingTrayApp()
            app.state = "recording"
            app._screen_monitor = capture.ScreenCaptureMonitor(self.shots, 0)
            with patch.object(capture.ImageGrab, "grab") as grab, \
                    patch.object(capture, "_get_foreground_window_title", return_value="Slides"), \
                    patch.object(capture, "monitors", return_value={"main": (0, 0, 1920, 1080)}):
                grab.return_value = Image.new("RGB", (128, 128))
                app._capture_command("pause")
                app._capture_command("action")
                grab.assert_not_called()
                app._capture_command("pause")
                app._capture_command("action")
                self.assertEqual(app._screen_monitor.captures[0].kind, "action")
                self.assertEqual(app.state, "recording")

    def test_monitor_change_mid_grab_discards_frame(self):
        before = {"selected": (-1920, 0, 0, 1080)}
        after = {"selected": (0, 0, 1920, 1080)}
        mon = capture.ScreenCaptureMonitor(self.shots, 0, area=CaptureArea("selected"))
        with patch.object(capture, "monitors", side_effect=[before, after]), \
                patch.object(capture, "_get_foreground_window_title", return_value="Slides"), \
                patch.object(capture.ImageGrab, "grab", return_value=Image.new("RGB", (128, 128))), \
                self.assertLogs(level="WARNING"):
            self.assertIsNone(mon.capture_now())
        self.assertTrue(mon.paused)
        self.assertFalse(list(self.shots.iterdir()))
