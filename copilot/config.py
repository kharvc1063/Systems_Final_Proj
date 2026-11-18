"""Settings for the Gemini connection, read from the environment and from .env in the repo root.

A variable already set in the environment wins over .env, so a teammate can override one value
without editing the file. No credentials are read here: the login comes from each person's own
gcloud profile (Application Default Credentials). See copilot/SETUP.md.
"""
import os
from dataclasses import dataclass
from pathlib import Path

import common

ENV_FILE = common.ROOT / ".env"
EXAMPLE_FILE = Path(__file__).with_name(".env.example")
THINKING_LEVELS = ("LOW", "MEDIUM", "HIGH")      # gemini-3.8-flash does not accept MINIMAL


class ConfigError(Exception):
    """A setting is missing or wrong. The message says how to fix it."""


@dataclass(frozen=True)
class Settings:
    project: str
    location: str
    model: str
    service_account: str | None
    thinking_level: str

    def login_command(self) -> str:
        account = self.service_account or "field-copilot@<project>.iam.gserviceaccount.com"
        return f"gcloud auth application-default login --impersonate-service-account={account}"


def read_env_file(path: Path) -> dict[str, str]:
    """KEY=VALUE lines. Blank lines and lines starting with # are skipped, quotes are removed."""
    if not path.exists():
        return {}
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def load() -> Settings:
    file_values = read_env_file(ENV_FILE)

    def get(key: str, default: str | None = None) -> str | None:
        return os.environ.get(key) or file_values.get(key) or default

    project = get("GOOGLE_CLOUD_PROJECT")
    if not project or project == "your-project-id":
        raise ConfigError(
            f"GOOGLE_CLOUD_PROJECT is not set. Copy {EXAMPLE_FILE.relative_to(common.ROOT).as_posix()} "
            f"to .env in the repo root and fill in the project ID. See copilot/SETUP.md.")
    level = get("COPILOT_THINKING_LEVEL", "MEDIUM").upper()
    if level not in THINKING_LEVELS:
        raise ConfigError(f"COPILOT_THINKING_LEVEL must be one of {', '.join(THINKING_LEVELS)}, not {level}.")
    return Settings(project=project,
                    location=get("GOOGLE_CLOUD_LOCATION", "global"),
                    model=get("COPILOT_MODEL", "gemini-3.8-flash"),
                    service_account=get("COPILOT_SERVICE_ACCOUNT"),
                    thinking_level=level)
