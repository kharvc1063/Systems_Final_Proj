"""The Field Copilot window (Tkinter), opened from Regression Studio or on its own.

    uv run --locked --with google-genai==3.4.0 --with matplotlib python -m copilot ui

Session.ask() takes 10 to 30 seconds, so it runs on a worker thread. The worker puts the answer
on a queue and the window checks the queue every 100 ms with after(), the same pattern
Regression_Studio.py uses for training. Only the main thread touches the widgets: Tk is not
thread-safe, like a C GUI loop that must not be called from an interrupt handler.

Garbage collection is paused while a worker runs (gc.disable in ask, gc.enable + gc.collect in
_poll). Python's cycle collector runs on whichever thread allocates, and objects that wrap a Tk
resource (matplotlib's chart image, fonts) delete it in their destructor: freed on the worker
thread, that Tcl call aborts the whole process (Windows fatal exception 0x80000003). With the
pause, such objects are only ever freed on the Tk thread.

Questions and answers are cards (copilot/ui_cards.py) embedded in a Text widget that scrolls
them. What a card shows is decided by ui_cards.card_model(), tested without a window.

The Answer checks panel on the right shows the online checks of copilot/checks.py for the last
answer as badges, with the conversation's pass count on top and latency, tools and tokens below.
The worker thread also appends each answer to results/copilot_online_log.jsonl (checks.append_log), so the UI never waits on the disk.
"""
import gc
import inspect
import json
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk

from copilot import agent, checks, registry
from copilot import ui_cards, ui_chart
from copilot.ui_cards import markdown_segments, meta_line  # noqa: F401  (used by tests and callers)
from copilot import ui_format as fmt
from copilot import ui_theme as th

BUTTON = th.BUTTON
BADGE = {checks.PASS: ("✓", th.GOOD), checks.FAIL: ("✕", th.FAIL), checks.NA: ("n/a", th.NONE)}
PANEL_TITLE = "Answer checks"
POLL_MS = 100
UNITS = ("A", "B", "C", "D", "E")
QUICK = {u: f"How is unit {u} doing?" for u in UNITS}
SIDEBAR_MIN_WIDTH = 230
DOT = 12                              # sidebar status dot, px
HEADER_TITLE = "Field Copilot"
HEADER_NOTE = "Efficiency of field units A to E · Baseline: model.py predictions · Test period from 1 Jul 2020"
PLACEHOLDER = "Ask about units A to E, for example: Why might unit B be below expectation?"
INTRO = ("Ask about the efficiency of units A to E, or pick a unit on the left. Answers take 10 to 30 "
         "seconds. Every number is checked against the tool results.\n\n")


# ---------------------------------------------------------------------------
# formatting, no widgets
# ---------------------------------------------------------------------------
def footer_text(answer: agent.Answer) -> str:
    """'11.7 s · 1 tool call · 7,414 tokens · no rewrite' under the checks."""
    m = checks.metrics(answer)
    parts = [f"{m['latency_s']:.1f} s" if m["latency_s"] is not None else "time n/a",
             f"{m['tool_calls']} tool call{'' if m['tool_calls'] == 1 else 's'}",
             f"{m['tokens']:,} tokens" if m["tokens"] else "tokens n/a",
             "rewritten once" if m["rewritten"] else "no rewrite"]
    return " · ".join(parts)


def session_line(passed: int, answered: int) -> tuple[str, str, str]:
    """(big text, small text, tone) for the conversation's pass count."""
    if not answered:
        return "–", "No answers yet in this conversation", "none"
    tone = "good" if passed == answered else "fail"
    return f"{passed} of {answered}", f"answer{'' if answered == 1 else 's'} passed every check", tone


def quality_rows(answer: agent.Answer) -> list[tuple[str, str, str]]:
    """(status, label, detail) for each online check of one answer."""
    return [(c.status, checks.LABELS[c.name], c.detail) for c in checks.online_checks(answer)]


def metric_lines(answer: agent.Answer) -> list[str]:
    m = checks.metrics(answer)
    lines = [f"Latency: {m['latency_s']:.1f} s" if m["latency_s"] is not None else "Latency: n/a",
             f"Tool calls: {m['tool_calls']}",
             f"Tokens: {m['tokens']:,}" if m["tokens"] else "Tokens: n/a",
             f"Rewrite asked: {'yes' if m['rewritten'] else 'no'}"]
    return lines


def sidebar_width(win: tk.Misc) -> int:
    """Wide enough for "Unit A" and the longest status label on one line, measured with the real
    fonts, so it also fits at 125% or 150% Windows display scaling."""
    name = th.measure(win, th.BODY_BOLD, "Unit A")
    chips = [chip for _, chip in fmt.CHIP.values()] + ["No baseline", "Failed"]
    chip = max(th.measure(win, th.SECONDARY_BOLD, c) for c in chips)
    return max(SIDEBAR_MIN_WIDTH, th.XS + DOT + 3 * th.S + 4 + name + th.M + chip + th.S + th.XS + 2)


def panel_width(win: tk.Misc) -> int:
    """Wide enough for a badge and the longest check label on one line, measured with the real
    fonts (like sidebar_width), and never narrower than ui_theme.PANEL_WIDTH."""
    badge = th.measure(win, th.SECONDARY_BOLD, "n/a") + 2 * th.M - 4
    label = max(th.measure(win, th.SECONDARY, text) for text in checks.LABELS.values())
    return max(th.PANEL_WIDTH, 2 * th.M + badge + th.S + label + th.S + 2)


def unit_statuses() -> dict[str, fmt.Status]:
    """The sidebar: each unit's status from assess_unit over its whole test period, through the
    same registry call the model uses. Deterministic, no LLM, about 0.04 s for all five."""
    return {u: fmt.status(registry.call("assess_unit", {"unit": u})) for u in UNITS}


# ---------------------------------------------------------------------------
# the window
# ---------------------------------------------------------------------------
class CopilotWindow:
    def __init__(self, root: tk.Misc, session_factory=agent.Session):
        self.session_factory = session_factory
        self.session = session_factory()
        self.results: queue.Queue = queue.Queue()
        self.steps: queue.Queue = queue.Queue()  # progress text from the worker's on_step
        self.busy = False
        self.started = 0.0
        self.answered = self.all_passed = 0      # this conversation, for the quality panel

        self.win = tk.Toplevel(root)
        self.win.title("Field Copilot")
        self.win.geometry(th.START_SIZE)
        self.win.minsize(*th.MIN_SIZE)
        self.win.configure(bg=th.BG)
        self._build()
        self.win.after(POLL_MS, self._poll)

    def _build(self):
        # our own Copilot.* styles: the Studio sets a global TButton font, which would otherwise
        # resize these buttons (and changing TButton here would resize the Studio's)
        th.configure(self.win)
        # slate header: title and subtitle on the left, conversation buttons on the right
        head = tk.Frame(self.win, bg=th.HEADER_BG)
        head.pack(fill=tk.X)
        buttons = tk.Frame(head, bg=th.HEADER_BG)
        buttons.pack(side=tk.RIGHT, padx=th.L, pady=th.M)
        self.new_button = th.header_button(buttons, "New conversation", self.new_conversation)
        self.new_button.pack(side=tk.RIGHT)
        self.quality_button = th.header_button(buttons, "Hide checks", self.toggle_quality)
        self.quality_button.pack(side=tk.RIGHT, padx=(0, th.S))
        titles = tk.Frame(head, bg=th.HEADER_BG)
        titles.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(th.L, 0), pady=th.M)
        tk.Label(titles, text=HEADER_TITLE, font=th.TITLE, bg=th.HEADER_BG, fg=th.HEADER_FG,
                 anchor="w").pack(fill=tk.X)
        self.header_note = tk.Label(titles, text=HEADER_NOTE, font=th.SECONDARY, bg=th.HEADER_BG,
                                    fg=th.HEADER_MUTED, justify="left", anchor="w")
        self.header_note.pack(fill=tk.X)
        # wrap to the space left of the buttons instead of clipping when the window is narrow
        titles.bind("<Configure>", lambda e: self.header_note.configure(wraplength=max(e.width - th.S, 200)))

        # the status line and the input bar are packed before the transcript, at the bottom, so a
        # short window shrinks the transcript instead of pushing the input bar out of sight
        status = tk.Frame(self.win, bg=th.BG)
        status.pack(side=tk.BOTTOM, fill=tk.X, padx=th.M, pady=(0, th.S))
        self.status_bar = status
        self.progress = th.BusyBar(status)       # packed only while answering (_set_busy)
        self.status = tk.Label(status, text="Ready", font=th.SECONDARY, bg=th.BG, fg=th.MUTED)
        self.status.pack(side=tk.LEFT)
        self.current_step = ""
        bottom = tk.Frame(self.win, bg=th.BG)
        bottom.pack(side=tk.BOTTOM, fill=tk.X, padx=th.M, pady=(th.XS, th.S))
        self.ask_button = th.accent_button(bottom, "Ask", lambda: self.ask(self.entry.get()))
        self.ask_button.pack(side=tk.RIGHT, padx=(th.S, 0))
        self.entry = ttk.Entry(bottom, font=th.BODY, style="Copilot.TEntry")
        self.entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=2)
        self.entry.bind("<Return>", lambda e: self.ask(self.entry.get()))
        # placeholder: a grey label over the empty entry (entry.get() never sees it)
        self.placeholder = tk.Label(self.entry, text=PLACEHOLDER, font=th.BODY, fg=th.NONE, bg="white",
                                    cursor="xterm")
        self.placeholder.bind("<Button-1>", lambda e: self.entry.focus_set())
        self.entry.bind("<KeyRelease>", lambda e: self._update_placeholder(), add="+")
        self._update_placeholder()

        body = tk.Frame(self.win, bg=th.BG)
        body.pack(fill=tk.BOTH, expand=True, padx=th.M, pady=(th.M, th.XS))
        # packed first on the left, so it stays the leftmost column
        self.sidebar_px = sidebar_width(self.win)
        self.sidebar = tk.Frame(body, width=self.sidebar_px, bg=th.CARD, highlightthickness=1,
                                highlightbackground=th.BORDER, highlightcolor=th.BORDER)
        self.sidebar.pack(side=tk.LEFT, fill=tk.Y, padx=(0, th.S))
        self.sidebar.pack_propagate(False)
        self.selected_unit: str | None = None
        self.build_sidebar()
        # packed first on the right, so it stays the rightmost column
        self.panel_px = panel_width(self.win)
        self.quality = tk.Frame(body, width=self.panel_px, bg=th.CARD, highlightthickness=1,
                                highlightbackground=th.BORDER, highlightcolor=th.BORDER)
        self.quality.pack(side=tk.RIGHT, fill=tk.Y, padx=(th.S, 0))
        self.quality.pack_propagate(False)       # keep the fixed width whatever the labels hold
        # middle column: the chart of the selected unit above the transcript
        self.center = tk.Frame(body, bg=th.BG)
        self.center.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.chart = ui_chart.ChartPane(self.center)
        self.chart.pack(side=tk.TOP, fill=tk.X, pady=(0, th.S))
        talk = tk.Frame(self.center, bg=th.BG)
        talk.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        # the transcript: a Text that only holds embedded cards, so it does the scrolling
        self.text = tk.Text(talk, wrap="word", font=th.BODY, relief="flat", padx=th.XS, pady=0,
                            state="disabled", cursor="arrow", bg=th.BG, fg=th.MUTED, borderwidth=0,
                            highlightthickness=0)
        scroll = ttk.Scrollbar(talk, command=self.text.yview)
        self.text.configure(yscrollcommand=scroll.set)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self._scroll = scroll
        self.text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.text.tag_configure("intro", foreground=th.MUTED, font=th.BODY, spacing1=th.S)
        self.cards: list[ui_cards.Strutted] = []
        self._plain: list[str] = []              # transcript() text
        self.text.bind("<Configure>", lambda e: self._resize_cards())

        self._write_intro()
        self.show_quality(None)
        self.entry.focus_set()

    # ------------------------------------------------------------ unit sidebar
    def build_sidebar(self):
        """One row per unit: coloured dot, name, status label, one short line."""
        for child in self.sidebar.winfo_children():
            child.destroy()
        tk.Label(self.sidebar, text="Units", font=th.HEADING, bg=th.CARD, fg=th.TEXT,
                 anchor="w").pack(fill=tk.X, padx=th.M, pady=(th.M, th.XS))
        tk.Label(self.sidebar, text="Whole test period · click to ask", font=th.SECONDARY,
                 bg=th.CARD, fg=th.MUTED, anchor="w", justify="left",
                 wraplength=self.sidebar_px - 2 * th.M).pack(fill=tk.X, padx=th.M, pady=(0, th.S))
        self.statuses = unit_statuses()
        self.unit_rows: dict[str, tk.Frame] = {}
        for unit, st in self.statuses.items():
            # name and status on one line (the width is measured to fit), the short line below
            row = tk.Frame(self.sidebar, bg=th.CARD, cursor="hand2")
            row.pack(fill=tk.X, padx=th.XS, pady=1)
            dot = tk.Canvas(row, width=DOT, height=DOT, bg=th.CARD, highlightthickness=0)
            dot.create_oval(1, 1, DOT - 1, DOT - 1, fill=th.TONES[st.tone], outline="")
            dot.grid(row=0, column=0, padx=(th.S + 4, th.S), pady=(th.S, 0))
            tk.Label(row, text=f"Unit {unit}", font=th.BODY_BOLD, bg=th.CARD, fg=th.TEXT,
                     anchor="w").grid(row=0, column=1, sticky="w", pady=(th.S - 2, 0))
            tk.Label(row, text=st.chip, font=th.SECONDARY_BOLD, bg=th.CARD, fg=th.TONES[st.tone],
                     anchor="e").grid(row=0, column=2, sticky="e", padx=(th.M, th.S), pady=(th.S - 2, 0))
            tk.Label(row, text=st.line, font=th.SECONDARY, bg=th.CARD, fg=th.MUTED, anchor="w",
                     justify="left", wraplength=self.sidebar_px - DOT - 4 * th.S).grid(
                row=1, column=1, columnspan=2, sticky="w", pady=(0, th.S - 2))
            row.columnconfigure(2, weight=1)
            for w in (row, *row.winfo_children()):
                w.bind("<Button-1>", lambda e, u=unit: self.select_unit(u))
            self.unit_rows[unit] = row
        self._paint_selection()

    def _paint_selection(self):
        for unit, row in self.unit_rows.items():
            bg = th.ACCENT_LIGHT if unit == self.selected_unit else th.CARD
            for w in (row, *row.winfo_children()):
                w.configure(bg=bg)

    def select_unit(self, unit: str):
        """Selects the unit and asks its quick question. Ignored while an answer is running."""
        if self.busy:
            return
        self.selected_unit = unit
        self._paint_selection()
        self.on_unit_selected(unit)
        self.ask(QUICK[unit])

    def on_unit_selected(self, unit: str):
        """Draws the selected unit's chart (deterministic data, no LLM)."""
        self.chart.show_unit(unit)

    # ------------------------------------------------------------ quality panel
    def _panel_label(self, text, fg=th.TEXT, font=th.SECONDARY, pady=(0, 2)):
        tk.Label(self.quality, text=text, fg=fg, bg=th.CARD, font=font, anchor="w", justify="left",
                 wraplength=self.panel_px - 2 * th.M).pack(fill=tk.X, padx=th.M, pady=pady)

    def show_quality(self, answer: agent.Answer | None):
        """Redraws the panel: conversation pass count, a badge per check of the last answer,
        and the answer's latency, tools and tokens as a footer (None: before the first answer)."""
        for child in self.quality.winfo_children():
            child.destroy()
        self.quality_labels = []                 # (status, label) shown, for the tests
        self._panel_label(PANEL_TITLE, font=th.HEADING, pady=(th.M, th.S))

        big, small, tone = session_line(self.all_passed, self.answered)
        self.session_count = big                 # for the tests
        tk.Label(self.quality, text=big, font=th.TITLE, bg=th.CARD, fg=th.TONES[tone],
                 anchor="w").pack(fill=tk.X, padx=th.M)
        self._panel_label(small, fg=th.MUTED, pady=(0, th.M))
        tk.Frame(self.quality, height=1, bg=th.BORDER).pack(fill=tk.X, padx=th.M, pady=(0, th.S))

        footer = tk.Frame(self.quality, bg=th.CARD)     # packed at the bottom before the rows
        footer.pack(side=tk.BOTTOM, fill=tk.X, padx=th.M, pady=(0, th.M))
        if answer is None:
            self._panel_label("Each answer is checked as it arrives.", fg=th.MUTED)
            return
        self._panel_label("Last answer", font=th.SECONDARY_BOLD, fg=th.MUTED, pady=(0, th.XS))
        badge_w = th.measure(self.quality, th.SECONDARY_BOLD, "n/a") + 2 * th.M - 4
        for status, label, detail in quality_rows(answer):
            text, colour = BADGE[status]
            row = tk.Frame(self.quality, bg=th.CARD)
            row.pack(fill=tk.X, padx=th.M, pady=2)
            ui_cards.Pill(row, text, colour, th.CARD, min_width=badge_w).pack(side=tk.LEFT)
            tk.Label(row, text=label, font=th.SECONDARY, bg=th.CARD,
                     fg=th.MUTED if status == checks.NA else th.TEXT, anchor="w").pack(side=tk.LEFT, padx=(th.S, 0))
            if detail and status == checks.FAIL:
                tk.Label(self.quality, text=detail, font=th.SECONDARY, bg=th.CARD, fg=th.FAIL, anchor="w",
                         justify="left", wraplength=self.panel_px - 2 * th.M - badge_w - th.S).pack(
                    fill=tk.X, padx=(th.M + badge_w + th.S, th.M))
            self.quality_labels.append((status, label))
        tk.Frame(footer, height=1, bg=th.BORDER).pack(fill=tk.X, pady=(0, th.S))
        self.footer_label = tk.Label(footer, text=footer_text(answer), font=th.SECONDARY, bg=th.CARD,
                                     fg=th.MUTED, anchor="w", justify="left", wraplength=self.panel_px - 2 * th.M)
        self.footer_label.pack(fill=tk.X)

    def toggle_quality(self):
        if self.quality.winfo_manager():
            self.quality.pack_forget()
            self.quality_button.configure(text="Show checks")
        else:
            self.quality.pack(side=tk.RIGHT, fill=tk.Y, padx=(th.S, 0), before=self.center)
            self.quality_button.configure(text="Hide checks")

    # ------------------------------------------------------------ helpers
    def _write_intro(self):
        self.text.configure(state="normal")
        self.text.insert("end", INTRO, ("intro",))
        self.text.configure(state="disabled")
        self._plain.append(INTRO)

    def _card_width(self) -> int:
        return max(self.text.winfo_width() - 2 * th.XS - 6, 200)

    def _add_card(self, card: ui_cards.Strutted, plain: str, top: ui_cards.Strutted | None = None):
        """Appends a card to the transcript and scrolls: to the end, or with `top` (the question
        of a new answer) at the top of the view, so a long answer is read from its start."""
        self.text.configure(state="normal")
        self.text.window_create("end", window=card)
        self.text.insert("end", "\n")
        self.text.configure(state="disabled")
        card.resize(self._card_width())
        ui_cards.forward_wheel(card, self.text)
        self.cards.append(card)
        self._plain.append(plain)
        # twice: once now, once after the cards have their final height (body text is fitted late)
        for delay in (0, 120):
            self.win.after(delay, lambda: self._scroll_to(top))

    def _scroll_to(self, top):
        if not self.text.winfo_exists():
            return
        if top is not None and top.winfo_exists():
            self.text.yview(str(top))            # an embedded window's path is a Text index
        else:
            self.text.see("end")

    def _resize_cards(self):
        width = self._card_width()
        for card in self.cards:
            card.resize(width)

    def transcript(self) -> str:
        return "\n".join(self._plain)

    def _update_placeholder(self):
        if self.entry.get() or self.busy:        # hidden over a disabled entry too
            self.placeholder.place_forget()
        else:
            self.placeholder.place(x=th.S, rely=0.5, anchor="w")

    def _set_busy(self, busy: bool, done_text: str = "Ready"):
        self.busy = busy
        for w in (self.entry, self.ask_button, self.new_button):
            _enable(w, not busy)
        self.ask_button.configure(bg=th.NONE if busy else th.ACCENT)   # a tk.Button keeps its colour
        if busy:
            self.win.focus_set()                 # park focus: the disabled entry would pass it on
            self.started = time.monotonic()
            self.current_step = "Thinking..."
            self.progress.pack(side=tk.LEFT, padx=(0, th.S), before=self.status)
            self.progress.start()
        else:
            self.progress.stop()
            self.progress.pack_forget()
            self.status.configure(text=done_text)
            self.entry.focus_set()
        self._update_placeholder()

    # ------------------------------------------------------------ actions
    def ask(self, question: str):
        question = question.strip()
        if self.busy or not question:
            return
        self.entry.delete(0, "end")
        self._update_placeholder()
        self._add_card(ui_cards.QuestionBubble(self.text, question), f"You: {question}")
        self._set_busy(True)
        session = self.session
        gc.disable()                             # see the module docstring; _poll turns it back on
        threading.Thread(target=self._worker, args=(session, question), daemon=True).start()

    def _worker(self, session, question: str):
        """Runs on the worker thread: no widget calls here, only the queues."""
        def on_step(text):
            self.steps.put((session, text))
        try:
            if takes_on_step(session):
                answer = session.ask(question, on_step=on_step)
            else:
                answer = session.ask(question)
        except Exception as e:                      # Session.ask catches its own errors; belt and braces
            answer = agent.Answer(question=question, error=f"{type(e).__name__}: {e}")
        try:
            checks.append_log(answer)
        except Exception:                           # a failed log line must never lose the answer
            pass
        self.results.put((session, answer))

    def _poll(self):
        if not self.win.winfo_exists():
            gc.enable()                          # window closed while a worker ran
            return
        try:
            while True:
                session, text = self.steps.get_nowait()
                if session is self.session:
                    self.current_step = text
        except queue.Empty:
            pass
        try:
            while True:
                session, answer = self.results.get_nowait()
                gc.enable()                      # the worker is done: collect here, on the Tk thread
                gc.collect()
                if session is self.session:         # drop answers from a conversation that was reset
                    self._show(answer)
                    self._set_busy(False, done_line(answer, time.monotonic() - self.started))
        except queue.Empty:
            pass
        if self.busy:
            self.status.configure(text=f"{self.current_step}  {time.monotonic() - self.started:.0f} s")
        self.win.after(POLL_MS, self._poll)

    def _show(self, answer: agent.Answer):
        model = ui_cards.card_model(answer)
        question = self.cards[-1] if self.cards else None
        self._add_card(ui_cards.AnswerCard(self.text, model), ui_cards.plain_text(model), top=question)
        self.answered += 1
        self.all_passed += checks.passed(checks.online_checks(answer))
        self.show_quality(answer)

    def new_conversation(self):
        if self.busy:
            return
        self.session = self.session_factory()
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.configure(state="disabled")
        for card in self.cards:
            card.destroy()
        self.cards, self._plain = [], []
        self._write_intro()
        self.answered = self.all_passed = 0
        self.show_quality(None)
        self.selected_unit = None
        self.build_sidebar()                     # data.py reloads if model.py was re-run
        self.chart.reset()


def takes_on_step(session) -> bool:
    """agent.Session.ask accepts on_step; test fakes and older sessions may not."""
    try:
        return "on_step" in inspect.signature(session.ask).parameters
    except (TypeError, ValueError):
        return False


def done_line(answer: agent.Answer, elapsed: float) -> str:
    """The status line after an answer: 'Done in 15.8 s' or 'Failed after 3.1 s'."""
    seconds = answer.latency_s if answer.latency_s is not None else elapsed
    return f"Failed after {seconds:.1f} s" if answer.error else f"Done in {seconds:.1f} s"


def _enable(widget, on: bool):
    """ttk widgets take state flags, classic tk widgets a state option."""
    if isinstance(widget, ttk.Widget):
        widget.state(["!disabled"] if on else ["disabled"])
    else:
        widget.configure(state="normal" if on else "disabled")


_windows: dict[int, CopilotWindow] = {}       # one copilot window per main window


def open_copilot(root: tk.Misc, session_factory=agent.Session) -> CopilotWindow:
    """Opens the copilot window, or brings the open one to the front."""
    existing = _windows.get(id(root))
    if existing is not None and existing.win.winfo_exists():
        existing.win.deiconify()
        existing.win.lift()
        existing.entry.focus_set()
        return existing
    window = CopilotWindow(root, session_factory)
    _windows[id(root)] = window
    return window


def main():
    """The window on its own, without Regression Studio."""
    th.enable_dpi_awareness()                 # before the first Tk root, or Windows ignores it
    root = tk.Tk()
    root.withdraw()
    window = open_copilot(root)
    window.win.protocol("WM_DELETE_WINDOW", root.destroy)
    root.mainloop()


if __name__ == "__main__":
    main()
