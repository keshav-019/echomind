from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict

APP_DIR = Path(__file__).resolve().parent
SERVICE_DIR = APP_DIR.parent
REPO_ROOT = SERVICE_DIR.parent.parent
DEFAULT_POLICY_PATH = REPO_ROOT / "policies" / "default.yaml"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=SERVICE_DIR / ".env", extra="ignore")

    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    host: str = "127.0.0.1"
    port: int = 8765
    policy_path: Path = DEFAULT_POLICY_PATH
    audit_log_path: Path = SERVICE_DIR / "data" / "audit.log"
    whisper_model_size: str = "base"
    piper_voice: str = "en_US-lessac-medium"
    voices_dir: Path = SERVICE_DIR / "data" / "voices"
    workflows_db_path: Path = SERVICE_DIR / "data" / "workflows.db"
    preferences_path: Path = SERVICE_DIR / "data" / "preferences.json"
    semantic_memory_db_path: Path = SERVICE_DIR / "data" / "memory.db"
    routines_path: Path = SERVICE_DIR / "data" / "routines.json"
    workspaces_path: Path = SERVICE_DIR / "data" / "workspaces.json"
    home_assistant_url: str = ""
    home_assistant_token: str = ""

    @property
    def policy_data(self) -> dict[str, Any]:
        if not self.policy_path.exists():
            return {}
        with self.policy_path.open("r", encoding="utf-8") as handle:
            return yaml.safe_load(handle) or {}


@lru_cache
def get_settings() -> Settings:
    return Settings()
