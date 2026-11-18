"""Tests for copilot/prompts.py: the prompt stays in sync with the code. No LLM involved.

    uv run --with pytest python -m pytest tests/ -v
"""
import re

from copilot import guard, policy, prompts, registry

PROMPT = prompts.system_prompt()


def test_every_verdict_has_wording():
    verdicts = set(re.findall(r"^  (\w+)\s{2,}", policy.__doc__, re.M)) - {"unconfirmed"}
    assert verdicts == set(prompts.VERDICT_WORDING)
    for v in verdicts:
        assert v in PROMPT


def test_thresholds_come_from_policy():
    assert f"{policy.BAND_PP} pp band" in PROMPT
    assert f"fewer than {policy.MIN_RECORDS}" in PROMPT


def test_every_tool_is_named():
    for name in registry.TOOLS:
        assert name in PROMPT, name


def test_causes_are_the_approved_list():
    assert [c["id"] for c in prompts.CAUSES] == ["C1", "C2", "C3", "C4", "C5"]
    assert prompts.C5_SENTENCE in PROMPT
    known = set(policy.CONTEXT) | {"outside_training_range_share", "unsteady_share"}
    for c in prompts.CAUSES:
        assert set(c["check"]) <= known, c["id"]    # every check is something assess_unit returns
        assert c["id"] in PROMPT


def test_record_positions_have_wording():
    assert set(prompts.POSITION_WORDING) == {"below_range", "inside_range", "above_range"}
    assert set(prompts.POSITION_WORDING) == {
        policy.record_position(0.5, 0.6, 0.7), policy.record_position(0.65, 0.6, 0.7),
        policy.record_position(0.8, 0.6, 0.7)}


def test_forbidden_phrases_are_in_the_prompt():
    for p in prompts.FORBIDDEN_PHRASES:
        assert p in PROMPT


def test_prompt_has_no_stray_numbers():
    """Numbers the LLM might repeat would fail the number check, except the thresholds and dates."""
    stray = guard.check_answer(PROMPT, [policy.THRESHOLDS, list(range(9))])["unsupported"]
    # the example numbers in the 2-decimal rule are meant to be there
    assert set(stray) <= {"3.59", "4", "0.7874", "78.74", "79"}, stray
