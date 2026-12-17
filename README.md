# Local Meeting Note-Taker (Windows — MS Teams & Google Meet)

A 1-click Windows System Tray app that captures **dual-channel meeting audio (system loopback + microphone)** and **change-detected screen slides**, then uses **Gemini 3.5 Flash** (supporting **English**, **Egyptian Arabic / العامية المصرية**, and mixed code-switching, with automatic `gemini-3.5-flash-lite` and local `faster-whisper` fallback) to produce **speaker-attributed Markdown notes with embedded screenshots** and **instant Notion auto-sync**.

> **Platform:** Windows 10 / 11 with Python 3.11+ installed.

---

## Quick Setup (1-Click)

1. Clone or unzip this folder anywhere on your Windows PC.
2. Double-click **`setup.cmd`** (or run `.\setup.cmd` in PowerShell / Command Prompt).
   - Creates `.venv` and installs all Python dependencies (automatically installs NVIDIA CUDA runtime only if an NVIDIA GPU is detected).
   - Creates `.env` from `.env.example` (if not already present).
   - Generates your local **`Meeting Note-Taker.lnk`** silent launcher shortcut.
   - Runs the test suite to verify everything works.
3. Add your API key(s) in **`.env`** (see below).

### Setting Up With Your Own AI Agent (Antigravity / Cursor / Claude Code)
Open this folder in your AI agent and paste:
> *"Run `setup.cmd` to install dependencies and verify tests. Then help me configure `.env` with my Gemini API key and (if I have Notion connected) create a `Meeting Notes` database with columns `Meeting` (Title), `Date`, `Platform` (Select: `Microsoft Teams`, `Google Meet`, `Other`), `Duration` (Text), `Participants` (Text), and `Action Items` (Number) and put its ID into `NOTION_DATABASE_ID`."*

---

## One-Time API Keys Setup

### 1. Gemini API Key (Primary Multimodal Engine)
1. Go to https://aistudio.google.com/apikey and click **Create API Key**.
   - *Privacy note:* If your meetings contain confidential work/client data, enable pay-as-you-go billing on Google AI Studio so you are covered by paid privacy terms (Google does not train on paid API data; typical cost is ~$0.01–$0.03 per hour-long meeting).
2. Open `.env` (or right-click the tray icon -> **Configure API Keys (.env)**), paste `GEMINI_API_KEY=...`, and save.
3. Verify:
   ```powershell
   .\.venv\Scripts\python.exe -m meeting_notetaker check-api
   ```

### 2. Notion Instant Auto-Sync (Optional)
1. Go to https://www.notion.so/my-integrations -> **New integration** (Internal) -> copy the **Internal Integration Secret** (`ntn_...`).
2. Create a **Meeting Notes** database in Notion (recommended columns: `Meeting` [Title], `Date`, `Platform` [Select: `Microsoft Teams`, `Google Meet`, `Other`], `Duration` [Text], `Participants` [Text], `Action Items` [Number]) — or pick any Notion page as a parent.
3. Open that database/page in Notion -> click **`...`** (top right) -> **Connections** -> select your new integration -> **Confirm**.
4. In `.env`, paste `NOTION_API_KEY=ntn_...` and set `NOTION_DATABASE_ID=<database URL or ID>` (or `NOTION_PARENT_PAGE_ID=<page URL or ID>`).
5. Verify:
   ```powershell
   .\.venv\Scripts\python.exe -m meeting_notetaker check-notion
   ```

---

## Daily Use (No Terminal Needed)
1. Double-click **`Meeting Note-Taker.lnk`** (launches silently in the Windows System Tray; right-click -> **Start with Windows** to launch automatically on login).
2. **Left-click** the blue microphone tray icon, **or** press **`Ctrl+Alt+N`** to start recording.
   - Icon turns **red** while capturing dual-channel audio + automatic screen slide changes.
   - Right-click -> **Snap Screenshot Now** anytime to force-capture an important slide/drawing.
3. **Left-click** the red icon, **or** press **`Ctrl+Alt+N`** again to stop.
   - Icon turns **amber** while Gemini identifies speakers, links screenshots, saves Markdown to `notes/`, and syncs straight to Notion (with screenshots uploaded natively).
   - A Windows notification pops when your notes are ready.
4. **Offline Safety Net:** If you are offline or have no API key configured, it automatically falls back to local `faster-whisper` and saves local Markdown notes with captured screenshots.

## Screenshots and minutes

Use **Capture Area** in the idle tray menu to select a monitor or drag a rectangle around a presentation. Escape cancels selection. The primary display is the initial default. The tray remembers the region relative to that display. If it disconnects or the rectangle no longer fits, screenshots pause and audio continues. Recheck the selection after changing display arrangements. A region records whatever is visible inside it, including overlapping windows.

When **Capture Screen Slides** is enabled, the tray checks once a second for a stable change across the region or a smaller tile. Automatic captures have a two-second minimum interval and a budget of 120 per hour of recording. Recent duplicates are skipped. Original-size JPEGs stay in the session folder. Gemini receives up to 20 preview images, with manual captures first. Manual captures beyond the preview limit still appear in the report.

| Recording shortcut | Function |
| --- | --- |
| Ctrl+Alt+S | Snap immediately |
| Ctrl+Alt+B | Bookmark this view |
| Ctrl+Alt+A | Flag the view for action review |
| Ctrl+Alt+P | Pause or resume screenshots while audio continues |

The tray shows the shortcuts available on this computer. Each command can also be selected from the tray. Bookmarks and action flags capture the current screen. A flag alone creates no assigned task.

Minutes group personal and team tasks, decisions, risks, dependencies and questions before timestamped chapters. Evidence shows actual transcript turns when quoted words match near the supplied timestamp. **Needs review** flags missing evidence or uncertain details. A matched quote still requires judgment about what the speaker meant. A **Nearby capture** is a time match only. Notes include the remaining manual bookmarks and selected automatic images in a gallery.

The existing Notion destination and auto-sync preference apply to the new pages. Embedded images upload to Notion. Transcript evidence and long transcripts are expandable. Keep the adjacent `.notion.json` sync record with the note so retries can resume acknowledged batches. Syncing identical content reuses the saved result. Changed reports create a new page. Check Notion after a lost network response before retrying, since the server may have accepted the write.

## Recovery and tray settings
- The tray turns red once the audio devices open. If a track stops, a notification identifies it and the other track continues.
- Choosing **Quit** during recording saves the audio before the app closes. On the next launch, right-click the tray icon and select **Unfinished Meetings** to process a saved or interrupted session. If notes are already processing, Quit waits for that task.
- For long meetings, the app retries each failed transcription interval once. If gaps remain, the local note and transcript show the missing times. Choose the meeting under **Unfinished Meetings** to retry only those intervals. The app keeps the original audio and waits for a complete transcript before automatic Notion sync.
- **Capture Screen Slides**, **Record Mic + Meeting**, and **Auto-Sync to Notion** are saved in `tray_settings.json` in the project folder.

## Transcription accuracy
- Set `MEETING_PROJECT_TERMS` in `.env` to a comma-separated list of approved project spellings (up to 600 characters). The app sends these hints with Gemini audio requests. Use the exact spelling of names, units and acronyms.
- `MEETING_GEMINI_MODEL` controls meeting analysis and short transcripts. For meetings over 15 minutes, `MEETING_GEMINI_TRANSCRIPT_MODEL` selects the separate audio transcription model (default `gemini-3.5-flash-lite`). Use an audio-capable model that supports JSON output via streamGenerateContent. A pending retry reuses its original transcription model.
- Local reprocessing of the app’s stereo archives transcribes each channel separately. The bundled English-only fallback can misrepresent Arabic speech. Review mixed-language recordings against the audio.
- Run `.\.venv\Scripts\python.exe -B -m benchmarks.offline_transcription` from the project folder to benchmark local `distil-small.en` on temporary synthetic clips using installed Windows voices David, Zira and Hoda. The scores count expected fields found in each transcript and exclude extra words from the calculation. The overlap test uses simultaneous speech on two tracks. The mixed samples join separately synthesized English and Egyptian Arabic phrases.

## Local Output Folders
- `notes/` — Structured `.md` meeting notes with embedded screenshots
- `screenshots/` — Timestamped slide/screen keyframes per meeting
- `transcripts/` — Speaker-attributed `.txt` and `.json` transcripts
- `recordings/` — Dual-channel audio + `*_meta.json`
- `logs/` — Background tray log (`tray.log`)

## Optional CLI Commands
```powershell
.\devices.cmd
.\record.cmd --title "Weekly Sync" --platform teams
.\.venv\Scripts\python.exe -m meeting_notetaker check-api
.\.venv\Scripts\python.exe -m meeting_notetaker check-notion
.\.venv\Scripts\python.exe -m meeting_notetaker sync-notion "notes\<meeting>.md"
```
