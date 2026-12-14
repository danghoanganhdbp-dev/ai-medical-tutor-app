"""Configuration and path management for AI Medical Tutor V1.0."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

from dotenv import dotenv_values, load_dotenv


SECRET_KEYS = ("GEMINI_API_KEY", "GITHUB_TOKEN")
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash"
DEFAULT_GEMINI_URL = "https://gemini.google.com/app"
SUPPORTED_GEMINI_MODELS = (
    "gemini-3.5-flash",
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
)


def _read_setting(key: str, default: str = "") -> str:
    """Read config from environment/.env first, falling back to Streamlit Cloud st.secrets."""
    val = os.getenv(key, "").strip()
    if val:
        return val
    try:
        import streamlit as st

        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return default


def get_project_root() -> Path:
    """Return the root directory of the project."""
    return Path(__file__).resolve().parent.parent


@dataclass
class AppConfig:
    """Runtime configuration loaded from .env and environment variables."""

    project_root: Path
    data_dir: Path
    db_path: Path
    knowledge_dir: Path
    backups_dir: Path
    env_path: Path
    gemini_api_key: str
    gemini_model: str
    gemini_gem_url: str
    github_kb_repo: str
    github_kb_branch: str
    github_kb_path: str
    github_backup_repo: str
    github_backup_branch: str
    github_backup_path: str
    github_token: str

    @classmethod
    def load(cls, project_root: Path | None = None) -> "AppConfig":
        """Load configuration from .env inside project_root."""
        root = project_root or get_project_root()
        env_path = root / ".env"
        if env_path.exists():
            load_dotenv(env_path, override=True)

        data_dir = root / "data"
        knowledge_dir = root / "knowledge_base"
        backups_dir = root / "backups"
        data_dir.mkdir(parents=True, exist_ok=True)
        knowledge_dir.mkdir(parents=True, exist_ok=True)
        (knowledge_dir / "ngoai_khoa").mkdir(parents=True, exist_ok=True)
        backups_dir.mkdir(parents=True, exist_ok=True)

        return cls(
            project_root=root,
            data_dir=data_dir,
            db_path=data_dir / "medical_tutor.db",
            knowledge_dir=knowledge_dir,
            backups_dir=backups_dir,
            env_path=env_path,
            gemini_api_key=_read_setting("GEMINI_API_KEY", ""),
            gemini_model=_read_setting("GEMINI_MODEL", DEFAULT_GEMINI_MODEL) or DEFAULT_GEMINI_MODEL,
            gemini_gem_url=_read_setting("GEMINI_GEM_URL", DEFAULT_GEMINI_URL) or DEFAULT_GEMINI_URL,
            github_kb_repo=_read_setting("GITHUB_KB_REPO", ""),
            github_kb_branch=_read_setting("GITHUB_KB_BRANCH", "main") or "main",
            github_kb_path=_read_setting("GITHUB_KB_PATH", ""),
            github_backup_repo=_read_setting("GITHUB_BACKUP_REPO", ""),
            github_backup_branch=_read_setting("GITHUB_BACKUP_BRANCH", "main") or "main",
            github_backup_path=_read_setting("GITHUB_BACKUP_PATH", "backups") or "backups",
            github_token=_read_setting("GITHUB_TOKEN", ""),
        )

    def save_env_updates(self, updates: Dict[str, str]) -> None:
        """Persist non-empty or explicitly updated settings to .env safely."""
        existing: Dict[str, str] = {}
        if self.env_path.exists():
            raw = dotenv_values(self.env_path)
            existing = {k: (v or "") for k, v in raw.items() if k}

        for key, value in updates.items():
            clean_val = (value or "").strip()
            existing[key] = clean_val
            os.environ[key] = clean_val

        ordered_keys = [
            "GEMINI_API_KEY",
            "GEMINI_MODEL",
            "GEMINI_GEM_URL",
            "GITHUB_KB_REPO",
            "GITHUB_KB_BRANCH",
            "GITHUB_KB_PATH",
            "GITHUB_BACKUP_REPO",
            "GITHUB_BACKUP_BRANCH",
            "GITHUB_BACKUP_PATH",
            "GITHUB_TOKEN",
        ]
        lines = []
        for k in ordered_keys:
            if k in existing:
                lines.append(f"{k}={existing[k]}")
        for k, v in existing.items():
            if k not in ordered_keys:
                lines.append(f"{k}={v}")

        self.env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def sanitized_summary(self) -> Dict[str, str]:
        """Return config metadata with secrets masked (never expose API keys or tokens)."""
        return {
            "gemini_model": self.gemini_model,
            "gemini_gem_url": self.gemini_gem_url,
            "gemini_api_key_configured": "yes" if self.gemini_api_key else "no",
            "github_kb_repo": self.github_kb_repo,
            "github_kb_branch": self.github_kb_branch,
            "github_kb_path": self.github_kb_path,
            "github_backup_repo": self.github_backup_repo,
            "github_backup_branch": self.github_backup_branch,
            "github_backup_path": self.github_backup_path,
            "github_token_configured": "yes" if self.github_token else "no",
        }
