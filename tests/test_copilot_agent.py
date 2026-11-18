"""Tests for copilot/agent.py with a scripted fake model. No network, no Google login.

    uv run --with pytest python -m pytest tests/ -v

The fake plays back a list of replies and records everything the loop sends, so each test
can check what the loop did with the tools, the number check and the sources.
"""
import pytest

from copilot import agent, guard, policy, tools
from copilot.llm import Reply


class FakeConversation:
    def __init__(self, replies):
        self.replies = list(replies)
        self.sent = []                      # ("text", str) or ("tools", [(call, result), ...])

    def _next(self):
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def send_text(self, text):
        self.sent.append(("text", text))
        return self._next()

    def send_tool_results(self, results):
        self.sent.append(("tools", results))
        return self._next()


def call(name, args, call_id=None):
    return (call_id or f"id-{name}", name, args)


def session(*replies):
    fake = FakeConversation(replies)
    return agent.Session(conversation=fake), fake


B_SUMMARY = tools.unit_summary("B")["data"]


# ------------------------------------------------------------- happy path
def test_tool_call_then_answer():
    s, fake = session(
        Reply("", [call("unit_summary", {"unit": "B"}, "c1")]),
        Reply(f"Unit B's mean deviation is {B_SUMMARY['mean_deviation_pp']} pp.", []),
    )
    a = s.ask("How is unit B doing?")
    assert a.error is None and a.warning is None and not a.rewritten
    assert a.guard["ok"] and a.guard["numbers_checked"] == 1
    assert a.tool_calls == [{"name": "unit_summary", "args": {"unit": "B"}, "ok": True, "error": None}]
    # the result went back matched to its call
    kind, results = fake.sent[1]
    (sent_call, result), = results
    assert kind == "tools" and sent_call == ("c1", "unit_summary", {"unit": "B"})
    assert result == tools.unit_summary("B")
    assert "processed/predictions.parquet" in a.sources["files"] and "F7" in a.sources["rules"]


def test_several_calls_in_one_round_keep_their_order():
    s, fake = session(
        Reply("", [call("unit_summary", {"unit": "A"}, "a"), call("unit_summary", {"unit": "B"}, "b")]),
        Reply("Done.", []),
    )
    s.ask("Compare A and B.")
    _, results = fake.sent[1]
    assert [c[0] for c, _ in results] == ["a", "b"]
    assert [r["data"]["unit"] for _, r in results] == ["A", "B"]


def test_sources_are_merged_without_duplicates():
    s, _ = session(
        Reply("", [call("unit_summary", {"unit": "B"})]),
        Reply("", [call("explain_rule", {"rule_id": "F6"})]),
        Reply("Done.", []),
    )
    a = s.ask("q")
    assert a.sources["rules"].count("F6") == 1
    assert "load_field.py" in a.sources["files"]


def test_tool_errors_are_passed_to_the_model():
    s, fake = session(Reply("", [call("unit_summary", {"unit": "D"})]), Reply("D has no test data.", []))
    a = s.ask("How is D?")
    assert a.tool_calls[0]["error"] == "no_test_records"
    _, results = fake.sent[1]
    assert results[0][1]["error"]["code"] == "no_test_records"


def test_bad_tool_request_from_the_model():
    s, _ = session(Reply("", [call("delete_everything", {})]), Reply("Sorry.", []))
    assert s.ask("q").tool_calls[0]["error"] == "unknown_tool"


# --------------------------------------------------------- number check
def test_unsupported_number_gets_one_rewrite_that_fixes_it():
    good = f"Mean deviation {B_SUMMARY['mean_deviation_pp']} pp."
    s, fake = session(
        Reply("", [call("unit_summary", {"unit": "B"})]),
        Reply("Mean deviation 9.99 pp.", []),
        Reply(good, []),
    )
    a = s.ask("How is B?")
    assert a.rewritten and a.warning is None and a.text == good and a.guard["ok"]
    assert fake.sent[2] == ("text", guard.rewrite_request(["9.99"]))


def test_rewrite_that_still_fails_shows_a_warning():
    s, _ = session(
        Reply("", [call("unit_summary", {"unit": "B"})]),
        Reply("Mean deviation 9.99 pp.", []),
        Reply("Mean deviation 8.88 pp.", []),
    )
    a = s.ask("How is B?")
    assert a.rewritten and a.text == "Mean deviation 8.88 pp."
    assert a.warning == guard.warning_text(["8.88"])


def test_rewrite_may_call_tools():
    s, _ = session(
        Reply("Mean deviation 3.285 pp.", []),                    # number before any tool call
        Reply("", [call("unit_summary", {"unit": "B"})]),
        Reply("Mean deviation 3.285 pp.", []),
    )
    a = s.ask("How is B?")
    assert a.rewritten and a.warning is None and len(a.tool_calls) == 1


def test_thresholds_may_be_quoted():
    s, _ = session(Reply(f"Fewer than {policy.MIN_RECORDS} records; band {policy.BAND_PP} pp.", []))
    assert s.ask("What are the thresholds?").guard["ok"]


def test_follow_up_may_use_numbers_from_earlier_questions():
    s, _ = session(
        Reply("", [call("unit_summary", {"unit": "B"})]),
        Reply("Checked.", []),
        Reply(f"As said, {B_SUMMARY['max_spread_pp']} pp is the widest spread.", []),
    )
    s.ask("How is B?")
    a = s.ask("What was the widest spread again?")
    assert a.guard["ok"] and not a.rewritten


def test_answer_without_tools_shows_earlier_sources():
    s, _ = session(
        Reply("", [call("unit_summary", {"unit": "B"})]),
        Reply("Checked.", []),
        Reply(f"The widest spread was {B_SUMMARY['max_spread_pp']} pp.", []),
    )
    first = s.ask("How is B?")
    follow = s.ask("Widest spread?")
    assert not first.sources_from_earlier
    assert follow.sources_from_earlier and follow.sources == first.sources


def test_refusal_without_data_gets_no_earlier_sources():
    s, _ = session(
        Reply("", [call("unit_summary", {"unit": "B"})]),
        Reply("Checked.", []),
        Reply("Forecasts are out of scope.", []),
    )
    s.ask("How is B?")
    a = s.ask("What will E be next month?")
    assert not a.sources_from_earlier and a.sources["files"] == []


def test_first_answer_without_tools_has_no_sources():
    s, _ = session(Reply("I can only answer about units A to E.", []))
    a = s.ask("How is unit Z?")
    assert not a.sources_from_earlier and a.sources["files"] == []


def test_date_from_tool_arguments_is_allowed():
    """The model asked for start=2020-10-01; the first record may be later, but the date is fine."""
    s, _ = session(
        Reply("", [call("assess_unit", {"unit": "B", "start": "2020-10-01"})]),
        Reply("Since 2020-10-01, B is unconfirmed.", []),
    )
    a = s.ask("How is B since October?")
    assert a.guard["ok"] and a.guard["dates_checked"] == 1


def test_made_up_date_is_caught():
    s, _ = session(
        Reply("", [call("unit_summary", {"unit": "E"})]),
        Reply("E's data runs to 2020-11-30.", []),
        Reply("E's data runs to 2020-12-11.", []),
    )
    a = s.ask("Until when does E's data go?")
    assert a.rewritten and a.guard["ok"] and a.warning is None


def test_test_period_start_may_be_quoted():
    s, _ = session(Reply("Expected values start on 2020-07-01.", []))
    assert s.ask("When does the test period start?").guard["ok"]


# ---------------------------------------------------------------- limits
def test_runaway_tool_loop_stops():
    loop = [Reply("", [call("list_units", {})]) for _ in range(agent.MAX_ROUNDS + 1)]
    s, _ = session(*loop)
    a = s.ask("q")
    assert a.error and "rounds" in a.error and a.text == ""
    assert len(a.tool_calls) == agent.MAX_ROUNDS


def test_empty_answer():
    s, _ = session(Reply("", []))
    assert "empty" in s.ask("q").error


def test_model_errors_become_messages():
    class Denied(Exception):
        code = 403
    s, _ = session(Denied("PERMISSION_DENIED"))
    s._settings = __import__("copilot.config", fromlist=["Settings"]).Settings(
        project="p", location="global", model="m", service_account="sa@p", thinking_level="MEDIUM")
    a = s.ask("q")
    assert "Token Creator" in a.error


def test_missing_setup_is_a_message(monkeypatch, tmp_path):
    from copilot import config
    monkeypatch.setattr(config, "ENV_FILE", tmp_path / ".env")
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    a = agent.Session().ask("q")                      # real Gemini path, stops at the settings
    assert a.error.startswith("Setup problem")


# ------------------------------------------------------------------ CLI
def test_cli_prints_answer_tools_and_check(capsys):
    from copilot import __main__ as cli
    s, _ = session(Reply("", [call("unit_summary", {"unit": "B"})]), Reply("B is checked.", []))
    assert cli.ask(["How is B?"], session=s) == 0
    out = capsys.readouterr().out
    assert "B is checked." in out and "unit_summary" in out and "number check: passed" in out


# ------------------------------------------------------------- token counts
def test_tokens_summed_over_requests():
    s, _ = session(
        Reply("", [call("unit_summary", {"unit": "B"})], {"prompt": 10, "output": 2, "thinking": 3, "total": 15}),
        Reply("No numbers here.", [], {"prompt": 20, "output": 5, "thinking": 0, "total": 25}),
    )
    a = s.ask("How is unit B doing?")
    assert a.tokens == {"prompt": 30, "output": 7, "thinking": 3, "total": 40}
    assert a.latency_s is not None and a.latency_s >= 0


def test_tokens_none_when_model_reports_none():
    s, _ = session(Reply("Hello.", []))
    assert s.ask("hi").tokens is None


# ------------------------------------------------------------- progress callback
def _b_replies():
    return (Reply("", [call("assess_unit", {"unit": "B"}, "c1")]),
            Reply(f"Unit B's mean deviation is {B_SUMMARY['mean_deviation_pp']} pp.", []))


def test_on_step_reports_each_step():
    s, _ = session(*_b_replies())
    steps = []
    s.ask("How is unit B doing?", on_step=steps.append)
    assert steps[0] == "Asking Gemini..." and "Calling assess_unit(B)..." in steps
    assert steps[-1].startswith("Checked ") and "number" in steps[-1]


def test_on_step_changes_nothing():
    s1, fake1 = session(*_b_replies())
    s2, fake2 = session(*_b_replies())
    a1 = s1.ask("How is unit B doing?")
    a2 = s2.ask("How is unit B doing?", on_step=lambda t: None)
    assert (a1.text, a1.tool_calls, a1.guard, a1.rewritten) == (a2.text, a2.tool_calls, a2.guard, a2.rewritten)
    assert fake1.sent == fake2.sent


def test_failing_on_step_is_ignored():
    def boom(text):
        raise RuntimeError("display broke")
    s, _ = session(*_b_replies())
    a = s.ask("How is unit B doing?", on_step=boom)
    assert a.error is None and a.guard["ok"]


def test_step_call_text():
    assert agent.step_call("assess_unit", {"unit": "B"}) == "assess_unit(B)"
    assert agent.step_call("get_deviations", {"unit": "B", "start": "2020-10-01"}) == \
        "get_deviations(B, start=2020-10-01)"
    assert agent.step_call("list_units", {}) == "list_units()"
