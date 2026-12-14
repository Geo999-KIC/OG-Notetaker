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
