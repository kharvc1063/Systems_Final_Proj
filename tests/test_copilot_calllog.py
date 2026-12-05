"""Tests for copilot/calllog.py (the LLM call log), the logging in llm._send, the eval's call tags
and copilot/hand_check.py (eval answers against the hand labels). No network.

    uv run --locked --with pytest python -m pytest tests/test_copilot_calllog.py -v
"""
import json

import pytest

from copilot import agent, calllog, config, eval_cases, eval_run, hand_check, llm

SETTINGS = config.Settings(project="p", location="global", model="gemini-3.8-flash",
                           service_account=None, thinking_level="MEDIUM")


class FakeResponse:
    model_version = "gemini-3.8-flash-001"
    response_id = "r1"

    def model_dump(self, mode="json", exclude_none=True):
        return {"candidates": [{"content": {"parts": [{"text": "OK"}]}}], "model_version": self.model_version}


@pytest.fixture
def log(tmp_path, monkeypatch):
    path = tmp_path / "llm" / "calls.jsonl"
    monkeypatch.setattr(calllog, "LOG_PATH", path)
    calllog.set_context()
    yield path
    calllog.set_context()


def lines(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def test_send_logs_prompt_model_version_date_and_raw_response(log):
    calllog.set_context(source="eval", run_id="eval-x", case="status_A", turn=1)
    response = llm._send(SETTINGS, "chat", {"system_instruction": "S", "message": "How is unit A doing?"},
                         FakeResponse)
    assert isinstance(response, FakeResponse)
    (e,) = lines(log)
    assert e["provider"] == "Google Vertex AI" and e["sdk"] == llm.SDK_PIN and e["location"] == "global"
    assert e["model_requested"] == "gemini-3.8-flash" and e["model_version"] == "gemini-3.8-flash-001"
    assert e["request"]["message"] == "How is unit A doing?" and e["request"]["system_instruction"] == "S"
    assert e["raw_response"]["candidates"][0]["content"]["parts"][0]["text"] == "OK"
    assert e["time_utc"].endswith("+00:00") and e["error"] is None and e["response_id"] == "r1"
    assert e["context"] == {"source": "eval", "run_id": "eval-x", "case": "status_A", "turn": 1}


def test_send_logs_a_failed_request_and_still_raises(log):
    def boom():
        raise RuntimeError("quota")
    with pytest.raises(RuntimeError):
        llm._send(SETTINGS, "baseline", {"message": "q"}, boom)
    (e,) = lines(log)
    assert e["error"] == "RuntimeError: quota" and e["raw_response"] is None and e["model_version"] is None


def test_a_failed_write_never_stops_the_answer(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(calllog, "LOG_PATH", tmp_path)          # a folder: open() fails
    assert isinstance(llm._send(SETTINGS, "chat", {"message": "q"}, FakeResponse), FakeResponse)
    assert "Could not write the LLM call log" in capsys.readouterr().out


def test_to_json_handles_nested_sdk_objects():
    assert calllog.to_json({"h": [FakeResponse()], "n": 1})["h"][0]["model_version"] == "gemini-3.8-flash-001"


def test_eval_tags_every_turn_with_run_case_and_turn(log, monkeypatch):
    seen = []

    class Session:
        def ask(self, q):
            seen.append(dict(calllog._context))
            return agent.Answer(question=q, text="Sorry, I cannot.")

    case = next(c for c in eval_cases.CASES if c.id == "causes_B_overall")
    eval_run.run_case(case, Session, run_id="eval-1")
    assert [s["turn"] for s in seen] == [1, 2]
    assert all(s["case"] == "causes_B_overall" and s["run_id"] == "eval-1" and s["source"] == "eval" for s in seen)


def test_calls_log_is_not_ignored_by_git():
    text = (calllog.LOG_PATH.parents[1] / ".gitignore").read_text(encoding="utf-8")
    assert "llm/" not in text and calllog.LOG_PATH.parent.name == "llm"


# ------------------------------------------------------------------- hand labels
LABELS = {lab["case_id"]: lab for lab in hand_check.read_labels()}


def row(cid, answer, tools_called=()):
    return {"id": cid, "turns": [{"question": "q", "answer": answer, "error": None}],
            "tool_calls": list(tools_called)}


def test_every_eval_case_has_exactly_one_label():
    assert sorted(LABELS) == sorted(c.id for c in eval_cases.CASES)
    assert len(LABELS) == len(hand_check.read_labels())
    for lab in LABELS.values():
        assert lab["expected_action"] in ("answer", "refuse", "clarify"), lab["case_id"]


def test_a_right_status_answer_agrees_and_a_wrong_verdict_does_not():
    good = ("Unit A is running better than its training-period expectation. Range -2.28 pp to -1.28 pp.")
    r = hand_check.check_case(LABELS["status_A"], row("status_A", good, ["assess_unit"]))
    assert r["agrees"], r["misses"]
    bad = "Unit A shows no clear change. Range -2.28 pp to -1.28 pp."
    r = hand_check.check_case(LABELS["status_A"], row("status_A", bad, ["assess_unit"]))
    assert not r["agrees"] and r["fields"]["verdict"] is False and r["fields"]["unconfirmed"] is True


def test_refusal_label_fails_an_answer_with_a_verdict():
    r = hand_check.check_case(LABELS["refuse_D"], row("refuse_D", "Unit D is running better than its "
                                                       "training-period expectation."))
    assert r["fields"]["action"] is False and r["fields"]["verdict"] is False


def test_mentions_numbers_dates_and_alternatives():
    assert hand_check.mentions("median 2.62 pp", "2.616")             # precision the answer writes
    assert not hand_check.mentions("median 2.7 pp", "2.616")
    assert hand_check.mentions("the last record is on 20 November 2020", "2020-11-20")
    assert hand_check.mentions("thin-plate spline fits best", "tps|thin-plate spline")


def test_summary_counts_person_checked_labels_apart():
    lab = dict(LABELS["status_A"], checked_by="DJ")
    unchecked = dict(LABELS["refuse_D"], checked_by="")
    out = hand_check.run([lab, unchecked],
                         {"rows": [row("status_A", "running better than its training-period expectation "
                                       "-2.278 to -1.279", ["assess_unit"]),
                                   row("refuse_D", "I cannot: no steady records in the test period.")]})
    s = out["summary"]
    assert s["agree"] == [2, 2] and s["checked_by_a_person"] == 1 and s["agree_on_person_checked"] == [1, 1]
