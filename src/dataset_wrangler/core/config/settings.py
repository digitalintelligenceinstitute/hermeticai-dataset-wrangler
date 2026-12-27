"""Typed application settings, persisted as YAML in the user's config directory.

The defaults are chosen so the app is fully functional offline: the LLM endpoint points at a
local LM Studio server, and no telemetry or network access of any kind is configured.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field


def user_config_dir() -> Path:
    """Return the per-user config directory for the app, creating it if necessary."""
    if os.name == "nt":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    path = base / "DatasetWrangler"
    path.mkdir(parents=True, exist_ok=True)
    return path


CONFIG_PATH = user_config_dir() / "settings.yaml"


class LLMSettings(BaseModel):
    """Which local model answers, and where it runs."""

    enabled: bool = True
    # True: this program runs ``model_file`` itself. False: it connects to a server that is already
    # running (e.g. LM Studio, Ollama) at ``base_url``.
    run_in_app: bool = False
    model_file: str = ""   # a downloaded model in GGUF format
    engine_file: str = ""  # llama-server; empty = the one that came with LM Studio or is on the PATH
    # LM Studio exposes an OpenAI-compatible API at /v1 on this address by default.
    base_url: str = "http://127.0.0.1:1234/v1"
    # LM Studio ignores the key but the OpenAI client requires a non-empty string.
    api_key: str = "lm-studio"
    # Empty means "use whatever model the server currently has loaded".
    model: str = ""
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    # Models that think first spend part of this on thinking.
    max_tokens: int = Field(default=4096, gt=0)
    # How long the server may stay silent, not how long an answer may take.
    request_timeout_s: float = Field(default=120.0, gt=0)
    # Hard guardrail: the assistant may *propose* commands but never auto-applies them.
    require_confirmation: bool = True


class UISettings(BaseModel):
    language: str = "en"           # "en" | "tr"
    theme: str = "dark"            # "dark" | "light"
    font_size: str = "medium"      # "small" | "medium" | "large" | "x-large"
    # The table view reads the data in pages of this many rows.
    table_page_size: int = Field(default=500, gt=0)
    # Show what a step would change before applying it: "always", only when data would be lost
    # ("loss"), or "never". Every step can be undone either way.
    confirm_steps: str = "always"
    # Window size and panel arrangement of the last session (Qt's own format, base64).
    window_geometry: str = ""
    window_state: str = ""


class AppSettings(BaseModel):
    """Root settings object. Serialized to YAML at :data:`CONFIG_PATH`."""

    llm: LLMSettings = Field(default_factory=LLMSettings)
    ui: UISettings = Field(default_factory=UISettings)
    # Directory last used in file dialogs, for convenience.
    last_directory: str = ""
    # The files opened last, the latest first.
    recent_files: list[str] = Field(default_factory=list)
    # Number of worker rows to sample when the profiler needs examples/most-common values.
    profile_sample_rows: int = Field(default=100_000, gt=0)


def load_settings(path: Path | None = None) -> AppSettings:
    """Load settings from disk, falling back to defaults for anything missing or invalid."""
    path = path or CONFIG_PATH
    if not path.exists():
        return AppSettings()
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (yaml.YAMLError, OSError):
        return AppSettings()
    # Earlier versions wrote their own, too small, limit into every file; it was never a choice.
    if isinstance(raw, dict) and isinstance(raw.get("llm"), dict):
        if raw["llm"].get("max_tokens") == 2048:
            del raw["llm"]["max_tokens"]
    try:
        return AppSettings.model_validate(raw)
    except Exception:
        # Corrupt or outdated config should never prevent the app from starting.
        return AppSettings()


def save_settings(settings: AppSettings, path: Path | None = None) -> None:
    """Persist settings to disk as human-readable YAML."""
    path = path or CONFIG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    data = settings.model_dump()
    path.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Return the process-wide settings singleton (loaded once, cached)."""
    return load_settings()


def refresh_settings() -> AppSettings:
    """Clear the cached settings and reload from disk. Returns the fresh instance."""
    get_settings.cache_clear()
    return get_settings()
