"""Tests for copilot/config.py and the login error messages. No network, no Google login.

    uv run --with pytest python -m pytest tests/ -v
"""
import pytest

from copilot import config, llm

KEYS = ("GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_LOCATION", "COPILOT_MODEL", "COPILOT_SERVICE_ACCOUNT",
        "COPILOT_THINKING_LEVEL")


@pytest.fixture
def env(monkeypatch, tmp_path):
    """An empty environment and a .env file in a temporary folder."""
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)
    path = tmp_path / ".env"
    monkeypatch.setattr(config, "ENV_FILE", path)
    return path


def test_reads_env_file_with_defaults(env):
    env.write_text("# comment\n\nGOOGLE_CLOUD_PROJECT=demo-project\n"
                   'COPILOT_SERVICE_ACCOUNT="field-copilot@demo-project.iam.gserviceaccount.com"\n')
    s = config.load()
    assert (s.project, s.location, s.model, s.thinking_level) == ("demo-project", "global",
                                                                  "gemini-3.8-flash", "MEDIUM")
    assert s.service_account == "field-copilot@demo-project.iam.gserviceaccount.com"
    assert "--impersonate-service-account=field-copilot@demo-project" in s.login_command()


def test_environment_wins_over_file(env, monkeypatch):
    env.write_text("GOOGLE_CLOUD_PROJECT=from-file\n")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "from-env")
    assert config.load().project == "from-env"


@pytest.mark.parametrize("content", ["", "GOOGLE_CLOUD_PROJECT=your-project-id\n"])
def test_missing_project_says_how_to_fix(env, content):
    env.write_text(content)
    with pytest.raises(config.ConfigError, match="copilot/.env.example"):
        config.load()


def test_no_env_file_at_all(env):
    with pytest.raises(config.ConfigError):
        config.load()


def test_bad_thinking_level(env):
    env.write_text("GOOGLE_CLOUD_PROJECT=p\nCOPILOT_THINKING_LEVEL=minimal\n")
    with pytest.raises(config.ConfigError, match="LOW, MEDIUM, HIGH"):
        config.load()


def test_example_file_lists_every_setting():
    text = config.EXAMPLE_FILE.read_text()
    for k in KEYS:
        assert k in text


# ------------------------------------------------------------ error messages
SETTINGS = config.Settings(project="p", location="global", model="gemini-3.8-flash",
                           service_account="field-copilot@p.iam.gserviceaccount.com", thinking_level="MEDIUM")


class FakeAPIError(Exception):
    def __init__(self, code, text):
        super().__init__(text)
        self.code = code


@pytest.mark.parametrize("error, phrase", [
    (FakeAPIError(403, "PERMISSION_DENIED"), "Token Creator"),
    (FakeAPIError(404, "NOT_FOUND"), "GOOGLE_CLOUD_LOCATION"),
    (FakeAPIError(429, "RESOURCE_EXHAUSTED"), "Quota"),
    (llm.LLMError("No Google login found"), "No Google login found"),
])
def test_error_messages(error, phrase):
    assert phrase in llm.explain_error(error, SETTINGS)


def test_permission_message_has_login_command():
    msg = llm.explain_error(FakeAPIError(403, "PERMISSION_DENIED"), SETTINGS)
    assert SETTINGS.login_command() in msg


def test_check_auth_without_env_file(env, capsys):
    from copilot import __main__ as cli
    assert cli.main(["check-auth"]) == 1
    assert "Setup problem" in capsys.readouterr().out
