"""Live tests against real Gemini. Skipped unless COPILOT_LIVE=1, so normal test runs make no
billed calls and need no login.

    $env:COPILOT_LIVE = "1"     (PowerShell)
    uv run --locked --with pytest --with google-genai==3.4.0 python -m pytest tests/test_copilot_live.py -v

These catch what the fake model cannot: SDK calls, function responses, thought signatures.
"""
import os

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("COPILOT_LIVE") != "1", reason="set COPILOT_LIVE=1 to run")


@pytest.fixture(scope="module")
def session():
    from copilot import agent
    return agent.Session()


def test_answers_with_tools_and_passes_the_number_check(session):
    a = session.ask("How is unit A doing?")
    assert a.error is None, a.error
    assert any(c["name"] == "assess_unit" for c in a.tool_calls)
    assert a.guard["ok"] and a.warning is None
    assert "better" in a.text.lower()                   # above_expected wording


def test_follow_up_in_the_same_conversation(session):
    a = session.ask("And unit D?")                      # needs the context of the first question
    assert a.error is None, a.error
    assert any(c.get("error") == "no_test_records" for c in a.tool_calls)
