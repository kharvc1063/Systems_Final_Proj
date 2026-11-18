"""Tests for copilot/ui_tk.py. Formatting without a window; the window with a hidden Tk root and a
fake session, so nothing pops up and nothing goes over the network.

    uv run --with pytest python -m pytest tests/ -v
"""
import threading
import time
import tkinter as tk
from tkinter import ttk

import json

import pytest

from copilot import agent, checks, ui_tk


@pytest.fixture(autouse=True)
def online_log(tmp_path, monkeypatch):
    """Answers in these tests go to a temporary log, not results/copilot_online_log.jsonl."""
    path = tmp_path / "online.jsonl"
    monkeypatch.setattr(checks, "LOG_PATH", path)
    return path


@pytest.fixture(autouse=True)
def gc_back_on():
    """A test that ends while a worker still runs must not leave garbage collection paused."""
    import gc
    yield
    gc.enable()


# ------------------------------------------------------------- formatting
def test_markdown_bold_bullets_headings():
    segs = ui_tk.markdown_segments("### Verdict\n**Inconclusive:** no conclusion.\n- Range: `a` to b\n---\nplain")
    text = "".join(s for s, _ in segs)
    assert "**" not in text and "`" not in text and "###" not in text and "---" not in text
    assert ("Verdict", ("heading",)) in segs
    assert ("Inconclusive:", ("bold",)) in segs
    assert ("  • ", ("bullet",)) in segs and ("a", ("bullet", "code")) in segs
    assert ("plain", ()) in segs


def test_nested_bullet_is_indented():
    segs = ui_tk.markdown_segments("- top\n  - nested")
    assert ("      • ", ("bullet",)) in segs


def test_numbers_survive_formatting():
    segs = ui_tk.markdown_segments("- **Median deviation:** 1.918 pp (-0.6655 to 3.932)")
    assert "1.918 pp (-0.6655 to 3.932)" in "".join(s for s, _ in segs)


def answer(**kw):
    base = dict(question="q", text="Answer.", guard={"ok": True, "numbers_checked": 7, "dates_checked": 2},
                tool_calls=[{"name": "assess_unit", "args": {"unit": "B", "start": "2020-10-01"},
                             "ok": True, "error": None}],
                sources={"files": ["processed/predictions.parquet"], "rules": ["F6", "F7"], "timestamps": []})
    base.update(kw)
    return agent.Answer(**base)


def test_meta_line():
    m = ui_tk.meta_line(answer())
    assert "assess_unit(B, start=2020-10-01) ok" in m
    assert "check: passed, 7 numbers, 2 dates" in m
    assert "processed/predictions.parquet · rules F6, F7" in m


def test_meta_line_flags():
    m = ui_tk.meta_line(answer(rewritten=True, sources_from_earlier=True, tool_calls=[]))
    assert "rewritten once" in m and "from earlier in this conversation" in m and "tools:" not in m
    err = [{"name": "assess_unit", "args": {"unit": "D"}, "ok": False, "error": "no_test_records"}]
    assert "assess_unit(D) no_test_records" in ui_tk.meta_line(answer(tool_calls=err))


# ----------------------------------------------------------------- window
class FakeSession:
    """Answers after an optional gate, and records the questions."""
    def __init__(self, reply="B is inconclusive.", gate=None, error=None):
        self.reply, self.gate, self.error, self.asked = reply, gate, error, []

    def ask(self, question):
        self.asked.append(question)
        if self.gate:
            self.gate.wait(5)
        return answer(question=question, text=self.reply, error=self.error)


@pytest.fixture
def root():
    # On this Windows setup Tcl now and then fails to read its own startup files (init.tcl,
    # auto.tcl) although they exist; a retry gets past it. Skip only if Tk really cannot start.
    for attempt in range(3):
        try:
            r = tk.Tk()
            break
        except tk.TclError as e:
            error = e
            time.sleep(0.2)
    else:
        pytest.skip(f"Tk could not start: {error}")
    r.withdraw()
    yield r
    ui_tk._windows.clear()
    r.destroy()


def pump(root, until, timeout=5.0):
    """Runs the Tk event loop until until() is true, like mainloop but with an exit."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        root.update()
        if until():
            return
        time.sleep(0.01)
    raise AssertionError("timed out waiting for the window")


def open_window(root, **kw):
    sessions = []

    def factory():
        s = FakeSession(**kw)
        sessions.append(s)
        return s
    w = ui_tk.open_copilot(root, session_factory=factory)
    w.win.withdraw()
    return w, sessions


def test_ask_shows_answer_and_meta(root):
    w, sessions = open_window(root)
    w.ask("How is unit B doing?")
    pump(root, lambda: not w.busy)
    t = w.transcript()
    assert "You: How is unit B doing?" in t and "B is inconclusive." in t
    assert "check: passed, 7 numbers, 2 dates" in t
    assert sessions[0].asked == ["How is unit B doing?"]
    assert w.ask_button.cget("state") == "normal"


def test_inputs_disabled_while_thinking(root):
    gate = threading.Event()
    w, sessions = open_window(root, gate=gate)
    w.ask("q1")
    root.update()
    assert w.busy and w.ask_button.cget("state") == "disabled" and w.entry.instate(["disabled"])
    w.ask("q2")                                       # ignored while busy
    gate.set()
    pump(root, lambda: not w.busy)
    assert sessions[0].asked == ["q1"]


def test_status_shows_elapsed_time(root):
    gate = threading.Event()
    w, _ = open_window(root, gate=gate)
    w.ask("q")
    pump(root, lambda: w.status.cget("text").startswith("Thinking"))
    assert w.progress.running and w.progress.winfo_manager() == "pack"
    gate.set()
    pump(root, lambda: not w.busy)
    assert w.status.cget("text").startswith("Done in ")
    assert not w.progress.running and w.progress.winfo_manager() == ""      # bar only while answering


# ------------------------------------------------------------------ live steps and input
class SteppingSession(FakeSession):
    """Reports progress like agent.Session, then waits for the gate."""
    def ask(self, question, on_step=None):
        on_step("Calling assess_unit(B)...")
        self.gate.wait(5)
        on_step("Checked 7 numbers and 2 dates")
        return answer(question=question, text="B is inconclusive.", latency_s=15.84)


def test_live_steps_then_done(root):
    gate = threading.Event()
    w = ui_tk.open_copilot(root, session_factory=lambda: SteppingSession(gate=gate))
    w.win.withdraw()
    w.ask("How is unit B doing?")
    pump(root, lambda: w.status.cget("text").startswith("Calling assess_unit(B)..."))
    gate.set()
    pump(root, lambda: not w.busy)
    assert w.status.cget("text") == "Done in 15.8 s"


def test_done_line_and_on_step_detection():
    assert ui_tk.done_line(answer(latency_s=15.84), 99) == "Done in 15.8 s"
    assert ui_tk.done_line(answer(error="x", latency_s=None), 3.14) == "Failed after 3.1 s"
    assert ui_tk.takes_on_step(SteppingSession()) and not ui_tk.takes_on_step(FakeSession())
    from copilot import agent as agent_module
    assert ui_tk.takes_on_step(agent_module.Session(conversation=object()))


def test_placeholder_shows_only_when_empty(root):
    w, _ = open_window(root)
    root.update()
    assert w.placeholder.winfo_manager() == "place" and w.entry.get() == ""
    w.entry.insert(0, "How is unit A doing?")
    w._update_placeholder()
    assert w.placeholder.winfo_manager() == ""
    w.entry.delete(0, "end")
    w._update_placeholder()
    assert w.placeholder.winfo_manager() == "place"


def test_enter_submits(root):
    # a withdrawn test window never gets keyboard focus, so check the binding, then use it
    w, sessions = open_window(root)
    assert w.entry.bind("<Return>")
    w.entry.insert(0, "How is unit C doing?")
    w.ask_button.invoke()                           # the same call the Return binding makes
    pump(root, lambda: not w.busy and sessions[0].asked)
    assert sessions[0].asked == ["How is unit C doing?"] and w.entry.get() == ""


def test_sidebar_row_asks_the_unit_question(root):
    w, sessions = open_window(root)
    w.select_unit("D")
    pump(root, lambda: not w.busy)
    assert sessions[0].asked == ["How is unit D doing?"] and w.selected_unit == "D"


def test_error_is_shown(root):
    w, _ = open_window(root, error="Google refused the request (permission).")
    w.ask("q")
    pump(root, lambda: not w.busy)
    assert "✖ Google refused the request" in w.transcript()
    card = w.cards[-1]
    assert card.model.kind == "error" and card.chip.text == "Failed" and not card.tiles


def test_warning_is_shown(root):
    class Warned(FakeSession):
        def ask(self, q):
            return answer(question=q, warning="Warning: unverified number(s) ...: 5.1")
    w = ui_tk.open_copilot(root, session_factory=Warned)
    w.win.withdraw()
    w.ask("q")
    pump(root, lambda: not w.busy)
    assert "⚠ Warning: unverified" in w.transcript()


def test_new_conversation_starts_fresh(root):
    w, sessions = open_window(root)
    w.ask("q")
    pump(root, lambda: not w.busy)
    w.new_conversation()
    assert len(sessions) == 2 and w.session is sessions[1]
    assert "You: q" not in w.transcript() and "Ask about" in w.transcript()


def test_answer_from_a_reset_conversation_is_dropped(root):
    gate = threading.Event()
    w, sessions = open_window(root, gate=gate)
    w.ask("old question")
    w.busy = False                                    # force a reset while the worker still runs
    w.new_conversation()
    gate.set()
    time.sleep(0.2)
    for _ in range(20):
        root.update()
    assert "B is inconclusive." not in w.transcript()


def test_window_opens_only_once(root):
    w1, _ = open_window(root)
    w2 = ui_tk.open_copilot(root)
    assert w1 is w2


def test_closed_window_can_be_reopened(root):
    w1, _ = open_window(root)
    w1.win.destroy()
    w2, _ = open_window(root)
    assert w2 is not w1 and w2.win.winfo_exists()


# ----------------------------------------------------------- quality panel
def test_quality_rows_and_metrics():
    rows = ui_tk.quality_rows(answer(latency_s=12.34, tokens={"total": 5100}))
    assert ("pass", "Numbers traced to tools", "7 numbers, 2 dates") in rows
    assert ("n/a", "Verdict wording", "") in rows            # no assess_unit result in this answer
    lines = ui_tk.metric_lines(answer(latency_s=12.34, tokens={"total": 5100}))
    assert lines == ["Latency: 12.3 s", "Tool calls: 1", "Tokens: 5,100", "Rewrite asked: no"]
    assert ui_tk.metric_lines(answer())[0] == "Latency: n/a"


def test_panel_updates_and_logs(root, online_log):
    w, _ = open_window(root, reply="Unit B is degraded.")
    assert w.quality_labels == []
    w.ask("How is unit B doing?")
    pump(root, lambda: not w.busy)
    assert ("fail", "No forbidden phrases") in w.quality_labels and w.answered == 1 and w.all_passed == 0
    record = json.loads(online_log.read_text(encoding="utf-8").splitlines()[0])
    assert record["question"] == "How is unit B doing?" and record["checks"]["forbidden"] == "fail"
    assert not record["passed"] and record["tools"] == ["assess_unit"]
    w.new_conversation()
    assert w.answered == 0 and w.quality_labels == []


def test_quality_panel_can_be_hidden(root):
    w, _ = open_window(root)
    assert w.quality.winfo_manager() == "pack"
    w.toggle_quality()
    assert w.quality.winfo_manager() == "" and w.quality_button.cget("text") == "Show checks"
    w.toggle_quality()
    assert w.quality.winfo_manager() == "pack" and w.quality_button.cget("text") == "Hide checks"


# ------------------------------------------------------------------ answer checks panel
def test_footer_and_session_line():
    a = answer(latency_s=15.84, tokens={"total": 7414})
    assert ui_tk.footer_text(a) == "15.8 s · 1 tool call · 7,414 tokens · no rewrite"
    assert ui_tk.footer_text(answer(rewritten=True, tool_calls=[])) == \
        "time n/a · 0 tool calls · tokens n/a · rewritten once"
    assert ui_tk.session_line(0, 0) == ("–", "No answers yet in this conversation", "none")
    assert ui_tk.session_line(3, 3) == ("3 of 3", "answers passed every check", "good")
    assert ui_tk.session_line(1, 2)[2] == "fail" and ui_tk.session_line(1, 1)[1] == "answer passed every check"


def test_panel_badges_count_and_footer(root):
    w, _ = open_window(root)
    assert w.session_count == "–"
    w.ask("q1")
    pump(root, lambda: not w.busy)
    assert w.session_count == "1 of 1"
    assert ("n/a", "Verdict wording") in w.quality_labels and ("pass", "Answer produced") in w.quality_labels
    badges = [g.text for row in w.quality.winfo_children() for g in row.winfo_children() if hasattr(g, "text")]
    assert "✓" in badges and "n/a" in badges and "–" not in badges
    assert w.footer_label.cget("text").endswith("no rewrite")


# ------------------------------------------------------------------ theme
def test_theme_window_uses_palette_and_min_size(root):
    from copilot import ui_theme as th
    w, _ = open_window(root)
    assert w.win.cget("bg") == th.BG and w.text.cget("bg") == th.BG
    assert w.win.minsize() == th.MIN_SIZE
    # only Copilot.* styles are touched: the global TButton style keeps whatever the host set
    assert ttk.Style(root).lookup("TButton", "font") != str(th.SECONDARY)


def test_dpi_awareness_never_raises():
    from copilot import ui_theme as th
    th.enable_dpi_awareness()
    th.enable_dpi_awareness()                 # a second call is refused by Windows, silently


# ------------------------------------------------------------------ header
def test_header_text_and_buttons(root):
    from copilot import ui_theme as th
    w, _ = open_window(root)
    assert w.header_note.cget("text") == ui_tk.HEADER_NOTE and "Studio" not in ui_tk.HEADER_NOTE
    assert "Baseline: model.py predictions" in ui_tk.HEADER_NOTE
    # both buttons live in the slate band now
    for b in (w.new_button, w.quality_button):
        assert b.master.cget("bg") == th.HEADER_BG


def test_new_conversation_button_disabled_while_thinking(root):
    gate = threading.Event()
    w, _ = open_window(root, gate=gate)
    w.ask("q1")
    root.update()
    assert w.new_button.cget("state") == "disabled"
    gate.set()
    pump(root, lambda: not w.busy)
    assert w.new_button.cget("state") == "normal"


# ------------------------------------------------------------------ sidebar
def test_sidebar_statuses_match_the_tool_output():
    from copilot import tools, ui_format
    st = ui_tk.unit_statuses()
    assert list(st) == list("ABCDE")
    for u, s in st.items():
        assert s == ui_format.status(tools.assess_unit(u))
    assert (st["B"].chip, st["B"].line) == ("Outside training range", "In range: below expected, +1.9 pp")
    assert (st["D"].tone, st["D"].chip, st["D"].line) == ("none", "No test data", "No steady test records")


def test_sidebar_rows_click_and_highlight(root):
    from copilot import ui_theme as th
    w, sessions = open_window(root)
    assert set(w.unit_rows) == set("ABCDE") and w.selected_unit is None
    w.select_unit("B")
    root.update()
    assert w.selected_unit == "B" and w.unit_rows["B"].cget("bg") == th.ACCENT_LIGHT
    assert w.unit_rows["A"].cget("bg") == th.CARD
    pump(root, lambda: not w.busy)
    assert sessions[0].asked == ["How is unit B doing?"]


def test_sidebar_click_ignored_while_thinking(root):
    gate = threading.Event()
    w, sessions = open_window(root, gate=gate)
    w.select_unit("A")
    root.update()
    w.select_unit("C")                               # busy: no second question, selection stays
    assert w.selected_unit == "A"
    gate.set()
    pump(root, lambda: not w.busy)
    assert sessions[0].asked == ["How is unit A doing?"]


# ------------------------------------------------------------------ answer cards
from copilot import tools, ui_cards, ui_format  # noqa: E402

B_RESULT = tools.assess_unit("B")
D_RESULT = tools.assess_unit("D")


def b_answer(**kw):
    return answer(text="For unit B the methods disagree on the direction, so no conclusion is possible.",
                  tool_results=[B_RESULT], **kw)


def d_answer(text=None):
    return answer(text=text if text is not None else D_RESULT["error"]["message"], tool_results=[D_RESULT],
                  tool_calls=[{"name": "assess_unit", "args": {"unit": "D"}, "ok": False,
                               "error": "no_test_records"}])


def test_card_model_verdict_comes_from_the_tool_result():
    m = ui_cards.card_model(b_answer())
    assert m.kind == "verdict" and m.chip == ("neutral", "Outside training range")
    assert m.in_range.startswith("On the 79 of 174 records inside the training range, all 8 methods agree")
    assert m.title == "Unit B · 6 Jul to 20 Nov 2020"
    assert m.reason == ui_format.status(B_RESULT).reason and m.note.startswith("Unconfirmed")
    assert m.tiles == ui_format.tiles(B_RESULT)
    assert "check: passed, 7 numbers, 2 dates" in m.details


def test_card_model_refusal_shows_the_reason_once():
    m = ui_cards.card_model(d_answer())
    assert (m.kind, m.chip, m.title) == ("refusal", ("none", "No test data"), "Unit D")
    assert m.reason == ui_format.status(D_RESULT).reason and m.tiles == [] and m.body == ""
    other = ui_cards.card_model(d_answer("Unit D cannot be assessed. Ask about A, B, C or E."))
    assert other.body.startswith("Unit D cannot")       # different words: kept under the reason


def test_card_model_plain_and_error():
    plain = ui_cards.card_model(answer(text="Rule F6 means steady."))
    assert plain.kind == "plain" and plain.chip is None and plain.tiles == []
    err = ui_cards.card_model(answer(error="Quota exceeded."))
    assert err.kind == "error" and err.chip == ("fail", "Failed") and err.reason == "Quota exceeded."


def _show(root, ans):
    class One(FakeSession):
        def ask(self, q):
            return ans
    w = ui_tk.open_copilot(root, session_factory=One)
    w.win.withdraw()
    w.ask("How is unit B doing?")
    pump(root, lambda: not w.busy)
    return w


def test_unit_b_card_tiles_match_the_tool_result(root):
    w = _show(root, b_answer())
    bubble, card = w.cards
    assert isinstance(bubble, ui_cards.QuestionBubble) and bubble.question == "How is unit B doing?"
    assert card.chip.text == "Outside training range" and len(card.tiles) == 4
    assert "79 of 174" in card.in_range_box.winfo_children()[1].cget("text")
    ev = B_RESULT["data"]["evidence"]
    shown = [[c.cget("text") for c in tile.winfo_children()] for tile, _ in card.tiles]
    assert shown[0] == ["Method range", ui_format.pp_range(ev["lowest_pp"], ev["highest_pp"]),
                        "expected minus measured"]
    assert shown[3] == ["Outside training range", "55%", "polytropic head: 87, speed: 17"]


def test_details_closed_by_default_and_toggle(root):
    w = _show(root, b_answer())
    card = w.cards[-1]
    assert not card.details_open and not card.details_frame.winfo_manager()
    card.toggle_details()
    assert card.details_open and card.details_frame.winfo_manager() == "pack"
    assert card.toggle.cget("text").startswith("▾")


def test_unit_d_card_is_a_clean_refusal(root):
    w = _show(root, d_answer())
    card = w.cards[-1]
    assert card.chip.text == "No test data" and card.tiles == [] and card.body is None
    assert "no steady records in the test period" in w.transcript()


def test_cards_follow_the_window_width(root):
    w = _show(root, b_answer())
    card = w.cards[-1]
    card.resize(900)
    assert int(card.strut.cget("width")) == 900
    card.resize(500)
    assert int(card.strut.cget("width")) == 500 and card.wrapped[0].cget("wraplength") < 500


def test_tiles_wrap_to_two_columns_when_narrow(root):
    w = _show(root, b_answer())
    card = w.cards[-1]
    assert card.layout_tiles(card.tile_min * 4 + 100) == 4
    assert card.layout_tiles(card.tile_min * 2 + 20) == 2
    assert card.tiles[2][0].grid_info()["row"] == 1          # third tile starts the second row
    assert card.layout_tiles(card.tile_min - 10) == 1


# ------------------------------------------------------------------ chart hook
def test_selecting_a_unit_updates_the_chart(root):
    from copilot import ui_chart
    w, _ = open_window(root)
    w.select_unit("D")
    assert w.chart.unit == "D" and w.chart.message == ui_chart.NO_BASELINE
    pump(root, lambda: not w.busy)
    w.new_conversation()
    assert w.chart.unit is None and w.chart.message == ui_chart.PICK_UNIT


# ------------------------------------------------------------------ thread safety
def test_no_tkinter_font_objects_in_the_ui():
    """A tkinter.font.Font deletes its Tcl font when garbage-collected; on the worker thread that
    aborts the process (0x80000003). The UI measures text with ui_theme.measure instead."""
    import pathlib
    for name in ("ui_tk.py", "ui_cards.py", "ui_chart.py", "ui_theme.py", "ui_format.py"):
        src = (pathlib.Path(ui_tk.__file__).parent / name).read_text(encoding="utf-8")
        code = "\n".join(line for line in src.splitlines() if not line.strip().startswith(('"', "#")))
        assert "tkfont" not in code and "font.Font(" not in code, name


def test_measure_without_font_objects(root):
    from copilot import ui_theme as th
    short, long = th.measure(root, th.BODY, "Unit A"), th.measure(root, th.BODY, "Unit A, a longer text")
    assert 0 < short < long and th.linespace(root, th.BODY) > 0


def test_garbage_collection_paused_while_a_worker_runs(root):
    """Tk-backed objects must only be freed on the Tk thread (module docstring of ui_tk)."""
    import gc
    gate = threading.Event()
    w, _ = open_window(root, gate=gate)
    assert gc.isenabled()
    w.ask("q1")
    assert not gc.isenabled()
    gate.set()
    pump(root, lambda: not w.busy)
    assert gc.isenabled()
