"""Regression tests with synthetic audio, no Windows devices or external services."""

import json
import tempfile
import threading
import unittest
import wave
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from meeting_notetaker import gemini_client as gemini
from meeting_notetaker import recorder, transcriber, tray
from meeting_notetaker.config import AppConfig, write_json_atomic
from meeting_notetaker.summarizer import process_recording_session
from meeting_notetaker.transcriber import TranscriptResult, load_transcript_json


class TestReliability(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.config = AppConfig(
            root_dir=root,
            recordings_dir=root / "recordings",
            screenshots_dir=root / "screenshots",
            transcripts_dir=root / "transcripts",
            notes_dir=root / "notes",
            models_dir=root / "models",
            logs_dir=root / "logs",
            env_file=root / ".env",
        )
        self.config.ensure_dirs()
        self.meta = self.config.recordings_dir / "test_meta.json"
        self.audio = self.config.recordings_dir / "test_others.wav"
        self.enterContext(patch.object(tray, "DEFAULT_CONFIG", self.config))
        self.enterContext(patch.object(tray.pystray, "Icon"))
        self.enterContext(patch.object(AppConfig, "get_gemini_api_key", return_value="mock"))
        self.enterContext(patch.object(AppConfig, "get_notion_api_key", return_value="mock"))

    def make_interrupted_recording(self):
        with wave.open(str(self.audio), "wb") as track:
            track.setnchannels(1)
            track.setsampwidth(2)
            track.setframerate(16000)
            track.writeframes(np.full(48000, 100, dtype=np.int16).tobytes())
        write_json_atomic(self.meta, {
            "session_id": "test",
            "started_at": "2026-12-15T11:00:00+02:00",
            "recording_pending": True,
            "others_wav": str(self.audio),
            "you_wav": str(self.audio.with_name("absent.wav")),
            "screenshots_dir": str(self.config.screenshots_dir),
        })

    def fake_devices(self):
        pa = self.enterContext(patch("pyaudiowpatch.PyAudio")).return_value.__enter__.return_value
        device = {"defaultSampleRate": 16000, "maxInputChannels": 1, "name": "Mock", "index": 0}
        self.enterContext(patch.object(recorder, "resolve_capture_devices", return_value=(device, device)))
        return pa

    def test_preferences_survive_restart(self):
        app = tray.MeetingTrayApp()
        app._on_toggle_screen(None, None)
        app._on_toggle_mic(None, None)
        app._on_toggle_notion_sync(None, None)
        restarted = tray.MeetingTrayApp()
        self.assertFalse(restarted.capture_screen)
        self.assertFalse(restarted.capture_mic)
        self.assertFalse(restarted.auto_sync_notion)

    def test_quit_during_capture_waits_for_pending_audio(self):
        pa = self.fake_devices()
        app = tray.MeetingTrayApp()
        app.capture_screen = False
        ready = threading.Event()
        closed = threading.Event()
        app.icon.stop.side_effect = closed.set
        app.icon.notify.side_effect = lambda *args: ready.set()

        def open_stream(**kwargs):
            kwargs["stream_callback"](b"\x10\x00" * 1600, 1600, {}, 0)
            return MagicMock()

        pa.open.side_effect = open_stream
        with patch.object(tray, "_detect_active_platform", return_value="teams"), \
                patch.object(tray, "process_recording_session") as process:
            app.toggle_recording()
            try:
                self.assertTrue(ready.wait(5))
                self.assertEqual(app.state, "recording")
                self.assertEqual(pa.open.call_count, 2)
                meta = next(self.config.recordings_dir.glob("*_meta.json"))
                self.assertNotIn("ended_at", json.loads(meta.read_text()))
            finally:
                app._on_quit(None, None)
                self.assertTrue(closed.wait(5))
            process.assert_not_called()
        saved = json.loads(meta.read_text())
        self.assertIn("ended_at", saved)
        for key in ("others_wav", "you_wav"):
            with wave.open(saved[key], "rb") as track:
                self.assertGreaterEqual(track.getnframes(), 1600)
        self.assertIn(meta, tray.MeetingTrayApp()._pending)

    def test_recover_interrupted_meeting_and_clear_pending_on_success(self):
        self.make_interrupted_recording()
        (self.config.screenshots_dir / "00m02s.jpg").touch()
        app = tray.MeetingTrayApp()
        with patch.object(app, "_reprocess") as resume:
            app._recovery_items()[0](app.icon)
            resume.assert_called_once_with(self.meta)
        with patch("meeting_notetaker.summarizer.transcribe_session", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                process_recording_session(self.meta, use_gemini=False, config=self.config)
        self.assertIn(self.meta, tray._pending_recordings())
        data = json.loads(self.meta.read_text())
        self.assertEqual(data["duration_seconds"], 3)
        self.assertIsNone(data["you_wav"])
        self.assertEqual(data["screenshots"][0]["timestamp_seconds"], 2)
        result = TranscriptResult(
            "test", "Meeting", "teams", data["started_at"], 3, "en", "mock", "cpu", [],
            self.config.transcripts_dir / "test.json", self.config.transcripts_dir / "test.txt",
        )
        with patch("meeting_notetaker.summarizer.transcribe_session", return_value=result):
            note = process_recording_session(
                self.meta, use_gemini=False, use_ollama=False, archive_audio=False, config=self.config
            )
        self.assertTrue(note.exists())
        self.assertFalse(tray._pending_recordings())

    def test_failed_mic_start_closes_loopback_without_reporting_ready(self):
        pa = self.fake_devices()
        stream = Mock()
        pa.open.side_effect = [stream, OSError("Unavailable")]
        ready = Mock()
        with self.assertRaises(OSError):
            recorder.record_meeting(config=self.config, on_ready=ready, capture_screen=False)
        ready.assert_not_called()
        stream.close.assert_called_once()

    def test_disconnected_mic_warns_once_and_meeting_continues(self):
        pa = self.fake_devices()
        loopback = Mock()
        mic = Mock()
        mic.is_active.return_value = False
        pa.open.side_effect = [loopback, mic]
        stop = threading.Event()
        warning = Mock()

        def check():
            if loopback.is_active.call_count == 2:
                stop.set()
            return True

        loopback.is_active.side_effect = check
        recorder.record_meeting(
            config=self.config, stop_event=stop, capture_screen=False,
            show_meter=False, on_warning=warning, duration_seconds=2,
        )
        self.assertEqual(loopback.is_active.call_count, 2)
        warning.assert_called_once()
        self.assertIn("Microphone", warning.call_args.args[0])

    def test_partial_transcript_retries_only_failed_interval_after_restart(self):
        self.make_interrupted_recording()
        self.enterContext(patch("meeting_notetaker.summarizer.transcribe_session", side_effect=AssertionError))
        self.enterContext(patch.object(gemini, "TRANSCRIPT_CHUNK_SEC", 1))
        self.enterContext(patch.object(gemini, "LONG_MEETING_THRESHOLD_SEC", 1))
        self.enterContext(patch.object(gemini.httpx, "Client"))
        self.enterContext(patch.object(gemini, "_delete_gemini_file"))
        sync = self.enterContext(patch.object(tray, "sync_markdown_note_to_notion"))
        calls = []

        def upload(client, path, *args, **kwargs):
            calls.append(path.stem)
            if path.stem == "test_slice1":
                raise OSError("synthetic failure")
            return "test", path.stem

        mock_upload = self.enterContext(patch.object(gemini, "_upload_file_to_gemini", side_effect=upload))
        response = {"transcript": [{"timestamp": "00:00", "text": "Synthetic speech"}]}
        engine = self.enterContext(patch.object(
            gemini, "_stream_generate_json", return_value=(response, "mock")
        ))
        model = self.enterContext(patch.object(AppConfig, "get_transcript_model", return_value="audio-test"))
        self.enterContext(patch.object(AppConfig, "get_project_terms", return_value="PMO, QA/QC"))
        app = tray.MeetingTrayApp()
        with self.assertLogs(level="WARNING"):
            app._process_meeting(self.meta)
        self.assertEqual(calls.count("test_slice1"), 2)
        sync.assert_not_called()
        self.assertTrue(self.audio.exists())
        self.assertIn("00:01–00:02", app.latest_note.read_text(encoding="utf-8"))
        transcript_path = self.config.transcripts_dir / "test.json"
        partial = load_transcript_json(transcript_path)
        self.assertEqual(partial.missing_ranges, [(1, 2)])
        self.assertIn("Partial transcript", partial.txt_path.read_text(encoding="utf-8"))

        restarted = tray.MeetingTrayApp()
        self.assertIn(self.meta, restarted._pending)
        mock_upload.reset_mock()
        mock_upload.side_effect = None
        mock_upload.return_value = ("test", "retry")
        model.return_value = "other-model"
        restarted._process_meeting(self.meta)
        self.assertEqual(engine.call_args.args[2], "audio-test")
        self.assertIn("PMO, QA/QC", engine.call_args.args[3][1]["text"])
        self.assertIn("PMO, QA/QC", engine.call_args_list[0].kwargs["parts"][1]["text"])
        mock_upload.assert_called_once()
        sync.assert_called_once()
        self.assertFalse(tray._pending_recordings())
        full = load_transcript_json(transcript_path)
        self.assertEqual(full.model, "gemini:audio-test")
        self.assertFalse(full.missing_ranges)
        self.assertEqual([s.start for s in full.segments], [0, 1, 2])
        self.assertNotIn("Partial transcript", restarted.latest_note.read_text(encoding="utf-8"))


    def test_local_archive_preserves_overlapping_speakers_and_actual_model(self):
        self.make_interrupted_recording()
        mic = self.audio.with_name("test_you.wav")
        with wave.open(str(mic), "wb") as track:
            track.setnchannels(1)
            track.setsampwidth(2)
            track.setframerate(16000)
            track.writeframes(np.full(48000, 500, dtype=np.int16).tobytes())
        meta = json.loads(self.meta.read_text())
        meta["you_wav"] = str(mic)
        write_json_atomic(self.meta, meta)
        recorder.recover_recording(self.meta)
        self.assertIsNotNone(gemini.archive_session_wavs(self.meta))
        local = self.config.models_dir / "distil-small.en"
        local.mkdir()
        (local / "model.bin").touch()
        calls = []

        def recognize(model, audio, speaker, language):
            calls.append((speaker, float(np.mean(np.abs(audio)))))
            return [transcriber.TranscriptSegment(0, 2, speaker, "RFI 023")]

        with patch.object(transcriber, "_load_whisper_model", return_value=(Mock(), "cpu")), \
                patch.object(transcriber, "_transcribe_samples", side_effect=recognize):
            result = transcriber.transcribe_session(
                self.meta, model_name="distil-medium.en", config=self.config
            )
        self.assertEqual([s.speaker for s in result.segments], ["Others", "You"])
        self.assertLess(calls[0][1], calls[1][1])
        self.assertEqual(result.model, "distil-small.en")
        self.assertIn("English-only", result.txt_path.read_text(encoding="utf-8"))

    def test_mono_archive_has_no_invented_second_speaker(self):
        self.make_interrupted_recording()
        archive = gemini.archive_session_wavs(self.meta)
        with patch.object(transcriber, "_transcribe_samples", return_value=[]) as decode:
            transcriber._transcribe_archive(Mock(), archive, "en")
        decode.assert_called_once()
        self.assertEqual(decode.call_args.args[2], "Speaker")
