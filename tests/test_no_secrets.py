"""Last line of defence: no credentials in Git.

    uv run --with pytest python -m pytest tests/ -v
"""
import subprocess

import pytest

import common

MARKERS = ('"private_key"', "BEGIN PRIVATE KEY", '"type": "service_account"', "refresh_token")


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=common.ROOT, capture_output=True, text=True, check=True).stdout


def test_no_tracked_file_holds_a_key():
    leaks = []
    for path in git("ls-files").splitlines():
        if path.startswith("tests/test_no_secrets.py"):
            continue
        try:
            text = (common.ROOT / path).read_text(encoding="utf-8")
        except (UnicodeDecodeError, FileNotFoundError, IsADirectoryError):
            continue                                  # binary or deleted files
        leaks += [f"{path}: {m}" for m in MARKERS if m in text]
    assert not leaks, leaks


@pytest.mark.parametrize("path", [".env", "my-key.json", "field-copilot-service-account.json",
                                  "application_default_credentials.json"])
def test_secret_files_are_ignored(path):
    assert git("check-ignore", path).strip() == path


def test_example_env_is_not_ignored():
    r = subprocess.run(["git", "check-ignore", "copilot/.env.example"], cwd=common.ROOT, capture_output=True)
    assert r.returncode == 1                              # 1 = not ignored
