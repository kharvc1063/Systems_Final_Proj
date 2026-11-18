"""The Field Copilot window (Tkinter), opened from Regression Studio or on its own.

    uv run --locked --with google-genai==3.4.0 python -m copilot ui

Session.ask() takes 10 to 30 seconds, so it runs on a worker thread. The worker puts the answer
on a queue and the window checks the queue every 100 ms with after(), the same pattern
Regression_Studio.py uses for training. Only the main thread touches the widgets: Tk is not
thread-safe, like a C GUI loop that must not be called from an interrupt handler.

Formatting and the summary line under each answer are plain functions (markdown_segments,
meta_line, quality_rows), so they are tested without a window.

The quality panel on the right shows the online checks of copilot/checks.py for the last answer,
and a running count for the conversation. The worker thread also appends each answer to
results/copilot_online_log.jsonl (checks.append_log), so the UI never waits on the disk.
"""
import json
import queue
import re
import threading
import time
import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

from copilot import agent, checks, registry
from copilot import ui_format as fmt
from copilot import ui_theme as th

PANEL_WIDTH = th.PANEL_WIDTH
BUTTON = th.BUTTON
SYMBOL = {checks.PASS: ("✔", th.GOOD), checks.FAIL: ("✖", th.FAIL), checks.NA: ("–", th.NONE)}
POLL_MS = 100
UNITS = ("A", "B", "C", "D", "E")
QUICK = {u: f"How is unit {u} doing?" for u in UNITS}
SIDEBAR_MIN_WIDTH = 230
DOT = 12                              # sidebar status dot, px
HEADER_TITLE = "Field Copilot"
HEADER_NOTE = "Efficiency of field units A to E · Baseline: model.py predictions · Test period from 1 Jul 2020"
INTRO = ("Ask about the efficiency of units A to E, or pick a unit on the left. Answers take 10 to 30 "
         "seconds. Every number is checked against the tool results.\n\n")


# ---------------------------------------------------------------------------
# formatting, no widgets
# ---------------------------------------------------------------------------
def _inline(text: str, base: tuple[str, ...]) -> list[tuple[str, tuple[str, ...]]]:
    """**bold** and `code` inside one line."""
    out = []
    for piece in re.split(r"(\*\*.+?\*\*|`[^`]+`)", text):
        if not piece:
            continue
        if piece.startswith("**") and piece.endswith("**") and len(piece) > 4:
            out.append((piece[2:-2], base + ("bold",)))
        elif piece.startswith("`") and piece.endswith("`") and len(piece) > 2:
            out.append((piece[1:-1], base + ("code",)))
        else:
            out.append((piece, base))
    return out


def markdown_segments(text: str) -> list[tuple[str, tuple[str, ...]]]:
    """The bit of Markdown Gemini writes, as (text, tags) for a Tk Text widget:
    headings, bullets, **bold**, `code`. Horizontal rules are dropped."""
    out = []
    for line in text.splitlines():
        if re.fullmatch(r"\s*(-{3,}|\*{3,}|_{3,})\s*", line):
            continue
        heading = re.match(r"\s*#{1,6}\s+(.*)", line)
        bullet = re.match(r"(\s*)[-*]\s+(.*)", line)
        if heading:
            out += _inline(heading.group(1).replace("**", ""), ("heading",))
        elif bullet:
            indent = "    " if len(bullet.group(1)) >= 2 else ""
            out.append((f"{indent}  • ", ("bullet",)))
            out += _inline(bullet.group(2), ("bullet",))
        else:
            out += _inline(line, ())
        out.append(("\n", ()))
    return out


def _call_text(call: dict) -> str:
    args = call["args"]
    shown = [str(args["unit"])] if "unit" in args else []
    shown += [f"{k}={v}" for k, v in args.items() if k != "unit"]
    status = "ok" if call["ok"] else call["error"]
    return f"{call['name']}({', '.join(shown)}) {status}"


def meta_line(answer: agent.Answer) -> str:
    """The small grey line under an answer: tools, number check, sources."""
    parts = []
    if answer.tool_calls:
        parts.append("tools: " + "; ".join(_call_text(c) for c in answer.tool_calls))
    if answer.guard:
        g = answer.guard
        check = f"check: {'passed' if g['ok'] else 'FAILED'}, {g['numbers_checked']} numbers, " \
                f"{g.get('dates_checked', 0)} dates"
        if answer.rewritten:
            check += ", rewritten once"
        parts.append(check)
    src = answer.sources
    if src["files"] or src["rules"]:
        where = " (from earlier in this conversation)" if answer.sources_from_earlier else ""
        parts.append(f"sources{where}: {', '.join(src['files'])}"
                     + (f" · rules {', '.join(src['rules'])}" if src["rules"] else ""))
    return "\n".join(parts)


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
    name = tkfont.Font(win, font=th.BODY_BOLD).measure("Unit A")
    chips = [chip for _, chip in fmt.CHIP.values()] + ["No baseline", "Failed"]
    chip = max(tkfont.Font(win, font=th.SECONDARY_BOLD).measure(c) for c in chips)
    return max(SIDEBAR_MIN_WIDTH, th.XS + DOT + 3 * th.S + 4 + name + th.M + chip + th.S + th.XS + 2)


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
        self.quality_button = th.header_button(buttons, "Hide quality", self.toggle_quality)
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
        self.progress = ttk.Progressbar(status, mode="determinate", length=160, value=0)
        self.progress.pack(side=tk.LEFT)
        self.status = tk.Label(status, text="Ready", font=th.SECONDARY, bg=th.BG, fg=th.MUTED)
        self.status.pack(side=tk.LEFT, padx=th.S)
        bottom = tk.Frame(self.win, bg=th.BG)
        bottom.pack(side=tk.BOTTOM, fill=tk.X, padx=th.M, pady=(th.XS, th.S))
        self.entry = ttk.Entry(bottom, font=th.BODY, style="Copilot.TEntry")
        self.entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.entry.bind("<Return>", lambda e: self.ask(self.entry.get()))
        self.ask_button = ttk.Button(bottom, text="Ask", style=BUTTON, command=lambda: self.ask(self.entry.get()))
        self.ask_button.pack(side=tk.LEFT, padx=(6, 0))

        body = tk.Frame(self.win, bg=th.BG)
        body.pack(fill=tk.BOTH, expand=True, padx=th.M, pady=(th.M, th.XS))
        # packed first on the left, so it stays the leftmost column
        self.sidebar_px = sidebar_width(self.win)
        self.sidebar = tk.Frame(body, width=self.sidebar_px, bg=th.CARD, highlightthickness=1,
                                highlightbackground=th.BORDER)
        self.sidebar.pack(side=tk.LEFT, fill=tk.Y, padx=(0, th.S))
        self.sidebar.pack_propagate(False)
        self.selected_unit: str | None = None
        self.build_sidebar()
        # packed first on the right, so it stays the rightmost column
        self.quality = tk.Frame(body, width=PANEL_WIDTH, bg=th.CARD, highlightthickness=1,
                                highlightbackground=th.BORDER)
        self.quality.pack(side=tk.RIGHT, fill=tk.Y, padx=(th.S, 0))
        self.quality.pack_propagate(False)       # keep the fixed width whatever the labels hold
        self.text = tk.Text(body, wrap="word", font=th.BODY, relief="flat", padx=th.CARD_PAD,
                            pady=th.CARD_PAD, state="disabled", cursor="arrow", bg=th.CARD, fg=th.TEXT,
                            highlightthickness=1, highlightbackground=th.BORDER, highlightcolor=th.BORDER)
        scroll = ttk.Scrollbar(body, command=self.text.yview)
        self.text.configure(yscrollcommand=scroll.set)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self._scroll = scroll
        self.text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        t = self.text
        t.tag_configure("you", font=th.BODY_BOLD, foreground=th.ACCENT, spacing1=th.M)
        t.tag_configure("label", font=th.BODY_BOLD, spacing1=th.S)
        t.tag_configure("bold", font=th.BODY_BOLD)
        t.tag_configure("code", font=th.MONO)
        t.tag_configure("heading", font=th.HEADING, spacing1=th.S)
        t.tag_configure("bullet", lmargin2=28)
        t.tag_configure("meta", font=th.SECONDARY, foreground=th.MUTED, spacing3=th.S)
        t.tag_configure("warning", foreground=th.WARN, font=th.BODY_BOLD)
        t.tag_configure("error", foreground=th.FAIL, font=th.BODY_BOLD)
        t.tag_configure("intro", foreground=th.MUTED)

        self._write([(INTRO, ("intro",))])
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
        """Hook for the chart (step 6)."""

    # ------------------------------------------------------------ quality panel
    def _panel_label(self, text, fg=th.TEXT, font=th.SECONDARY, pady=(0, 2)):
        tk.Label(self.quality, text=text, fg=fg, bg=th.CARD, font=font, anchor="w", justify="left",
                 wraplength=PANEL_WIDTH - 2 * th.M).pack(fill=tk.X, padx=th.M, pady=pady)

    def show_quality(self, answer: agent.Answer | None):
        """Redraws the panel for the last answer (None: before the first answer)."""
        for child in self.quality.winfo_children():
            child.destroy()
        self.quality_labels = []                 # (status, label) shown, for the tests
        self._panel_label("Answer quality", font=th.HEADING, pady=(th.M, th.S))
        if answer is None:
            self._panel_label("Checks on each answer appear here.", fg=th.MUTED)
        else:
            for status, label, detail in quality_rows(answer):
                symbol, colour = SYMBOL[status]
                self._panel_label(f"{symbol}  {label}", fg=colour)
                if detail and status == checks.FAIL:
                    self._panel_label(f"     {detail}", fg=th.MUTED, font=th.SECONDARY)
                self.quality_labels.append((status, label))
            self._panel_label("", pady=(2, 0))
            for line in metric_lines(answer):
                self._panel_label(line, fg=th.MUTED)
        if self.answered:
            self._panel_label(f"This conversation: {self.all_passed} of {self.answered} answers passed "
                              "every check", fg=th.MUTED, pady=(10, 2))
        self._panel_label("– means the check does not apply to this answer.", fg=th.MUTED,
                          font=th.SECONDARY, pady=(th.M, th.XS))

    def toggle_quality(self):
        if self.quality.winfo_manager():
            self.quality.pack_forget()
            self.quality_button.configure(text="Show quality")
        else:
            self.quality.pack(side=tk.RIGHT, fill=tk.Y, padx=(8, 0), before=self._scroll)
            self.quality_button.configure(text="Hide quality")

    # ------------------------------------------------------------ helpers
    def _write(self, segments):
        self.text.configure(state="normal")
        for chunk, tags in segments:
            self.text.insert("end", chunk, tags)
        self.text.configure(state="disabled")
        self.text.see("end")

    def transcript(self) -> str:
        return self.text.get("1.0", "end")

    def _set_busy(self, busy: bool):
        self.busy = busy
        for w in (self.entry, self.ask_button, self.new_button):
            _enable(w, not busy)
        if busy:
            self.started = time.monotonic()
            self.progress.configure(mode="indeterminate")
            self.progress.start(12)
        else:
            self.progress.stop()
            # an indeterminate bar always draws its block; an empty determinate bar draws nothing
            self.progress.configure(mode="determinate", value=0)
            self.status.configure(text="Ready")
            self.entry.focus_set()

    # ------------------------------------------------------------ actions
    def ask(self, question: str):
        question = question.strip()
        if self.busy or not question:
            return
        self.entry.delete(0, "end")
        self._write([("You: ", ("you",)), (question + "\n", ("you",))])
        self._set_busy(True)
        session = self.session
        threading.Thread(target=self._worker, args=(session, question), daemon=True).start()

    def _worker(self, session, question: str):
        """Runs on the worker thread: no widget calls here, only the queue."""
        try:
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
            return
        try:
            while True:
                session, answer = self.results.get_nowait()
                if session is self.session:         # drop answers from a conversation that was reset
                    self._show(answer)
                    self._set_busy(False)
        except queue.Empty:
            pass
        if self.busy:
            self.status.configure(text=f"Thinking... {time.monotonic() - self.started:.0f} s")
        self.win.after(POLL_MS, self._poll)

    def _show(self, answer: agent.Answer):
        segs = [("Copilot:\n", ("label",))]
        if answer.error:
            segs.append((f"✖ {answer.error}\n", ("error",)))
        else:
            segs += markdown_segments(answer.text)
            if answer.warning:
                segs.append((f"⚠ {answer.warning}\n", ("warning",)))
        meta = meta_line(answer)
        if meta:
            segs.append((meta + "\n", ("meta",)))
        self._write(segs)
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
        self._write([(INTRO, ("intro",))])
        self.answered = self.all_passed = 0
        self.show_quality(None)
        self.selected_unit = None
        self.build_sidebar()                     # data.py reloads if model.py was re-run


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
