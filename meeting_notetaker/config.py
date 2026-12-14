"""Configuration, .env loader, and directory helpers for Meeting Notetaker."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def read_dotenv_values(env_path: Path) -> dict[str, str]:
    """Parse simple KEY=VALUE lines from a local .env file without extra dependencies."""
    values: dict[str, str] = {}
    if not env_path.exists():
        return values
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key:
                values[key] = val
    except Exception:
        pass
    return values


@dataclass(frozen=True)
class AppConfig:
    root_dir: Path = PROJECT_ROOT
    recordings_dir: Path = PROJECT_ROOT / "recordings"
    screenshots_dir: Path = PROJECT_ROOT / "screenshots"
    transcripts_dir: Path = PROJECT_ROOT / "transcripts"
    notes_dir: Path = PROJECT_ROOT / "notes"
    models_dir: Path = PROJECT_ROOT / "models"
    logs_dir: Path = PROJECT_ROOT / "logs"
    env_file: Path = PROJECT_ROOT / ".env"
    # Local Whisper fallback settings (runs offline on RTX 4050; English-only model)
    whisper_model: str = os.environ.get("MEETING_WHISPER_MODEL", "distil-medium.en")
    language: str = os.environ.get("MEETING_LANGUAGE", "en")
    # Spoken & output language settings for Gemini (supports English + Egyptian Arabic seamlessly)
    spoken_languages: str = os.environ.get(
        "MEETING_SPOKEN_LANGUAGES", "English and Egyptian Arabic (العامية المصرية)"
    )
    notes_language: str = os.environ.get("MEETING_NOTES_LANGUAGE", "English")
    device: str = os.environ.get("MEETING_WHISPER_DEVICE", "auto")
    compute_type: str = os.environ.get("MEETING_COMPUTE_TYPE", "auto")
    sample_rate: int = 16000
    # Gemini API settings (primary multimodal engine: audio + speaker ID + screenshots)
    gemini_model: str = os.environ.get("MEETING_GEMINI_MODEL", "gemini-3.5-flash")
    # Local Ollama fallback settings
    ollama_model: str = os.environ.get("MEETING_OLLAMA_MODEL", "qwen2.5:7b")
    ollama_base_url: str = os.environ.get("MEETING_OLLAMA_URL", "http://127.0.0.1:11434")

    def ensure_dirs(self) -> None:
        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        self.screenshots_dir.mkdir(parents=True, exist_ok=True)
        self.transcripts_dir.mkdir(parents=True, exist_ok=True)
        self.notes_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    def get_gemini_api_key(self) -> str | None:
        """Read GEMINI_API_KEY live from environment or local .env file."""
        env_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if env_key:
            return env_key
        dotenv = read_dotenv_values(self.env_file)
        file_key = dotenv.get("GEMINI_API_KEY", "").strip()
        if file_key and file_key != "PASTE_YOUR_GEMINI_API_KEY_HERE":
            return file_key
        return None

    def get_gemini_model(self) -> str:
        env_model = os.environ.get("MEETING_GEMINI_MODEL", "").strip()
        if env_model:
            return env_model
        dotenv = read_dotenv_values(self.env_file)
        return dotenv.get("MEETING_GEMINI_MODEL", "").strip() or self.gemini_model

    def get_notion_api_key(self) -> str | None:
        """Read NOTION_API_KEY live from environment or local .env file."""
        env_key = os.environ.get("NOTION_API_KEY", "").strip()
        if env_key:
            return env_key
        dotenv = read_dotenv_values(self.env_file)
        file_key = dotenv.get("NOTION_API_KEY", "").strip()
        if file_key and file_key != "PASTE_YOUR_NOTION_INTEGRATION_TOKEN_HERE":
            return file_key
        return None

    def get_notion_database_id(self) -> str | None:
        env_val = os.environ.get("NOTION_DATABASE_ID", "").strip()
        if env_val:
            return env_val
        dotenv = read_dotenv_values(self.env_file)
        val = dotenv.get("NOTION_DATABASE_ID", "").strip()
        return val or None

    def get_notion_parent_page_id(self) -> str | None:
        env_val = os.environ.get("NOTION_PARENT_PAGE_ID", "").strip()
        if env_val:
            return env_val
        dotenv = read_dotenv_values(self.env_file)
        val = dotenv.get("NOTION_PARENT_PAGE_ID", "").strip()
        return val or None


DEFAULT_CONFIG = AppConfig()
