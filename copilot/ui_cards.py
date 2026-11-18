"""The question bubbles and answer cards of the copilot window.

card_model(answer) decides what a card shows, with no widgets, so it is tested on its own.
Every number on a card outside the answer text comes from the structured tool result through
ui_format (status chip, period, tiles); nothing is parsed out of the LLM's text.

An answer card, top to bottom:
  1. status chip (coloured pill)          ui_format.status(result)
  2. unit and period                      "Unit B · 6 Jul to 20 Nov 2020"
  3. one-sentence reason                  the fixed verdict wording (prompts.VERDICT_WORDING)
  4. four metric tiles                    ui_format.tiles(result)
  5. the answer text                      as the model wrote it (checked by guard.py)
  6. "How this was computed", closed      tools, number check, sources, rules
Refusals (no test records) get a grey chip and errors a red one, with the reason and no tiles.
Answers with no assess_unit result (a lookup, a rule) are a plain card: text and step 6 only.

The cards are frames embedded in the window's Text widget, which does the scrolling. A frame
has no width of its own there, so each card holds a zero-height "strut" frame set to the
Text's width, and resize() updates the strut and every wrap length when the window changes.
"""
import re
import tkinter as tk
from dataclasses import dataclass, field

from copilot import agent
from copilot import ui_format as fmt
from copilot import ui_theme as th

TILE_BG = "#F9FAFB"


# ---------------------------------------------------------------------------
# text formatting, no widgets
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
    """How the answer was computed: tools, number check, sources."""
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


# ---------------------------------------------------------------------------
# what a card shows, no widgets
# ---------------------------------------------------------------------------
@dataclass
class CardModel:
    kind: str                                   # verdict, refusal, error or plain
    chip: tuple[str, str] | None = None         # (tone, text)
    title: str | None = None                    # "Unit B · 6 Jul to 20 Nov 2020"
    reason: str | None = None
    note: str = ""                              # unconfirmed flag
    tiles: list[tuple[str, str, str]] = field(default_factory=list)
    body: str = ""                              # the model's answer text
    warning: str | None = None                  # unverified numbers after the rewrite
    details: str = ""                           # "How this was computed"
    in_range: str = ""                          # the verdict on the records inside the training range


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower())


def _refused_unit(answer: agent.Answer) -> str | None:
    for c in answer.tool_calls:
        if c["error"] == "no_test_records":
            return c["args"].get("unit")
    return None


def card_model(answer: agent.Answer) -> CardModel:
    details = meta_line(answer)
    if answer.error:
        return CardModel("error", ("fail", "Failed"), reason=answer.error, details=details)
    result = fmt.card_result(answer.tool_results)
    if result is None:
        return CardModel("plain", body=answer.text, warning=answer.warning, details=details)
    st = fmt.status(result)
    if not result["ok"]:
        unit = _refused_unit(answer)
        # the model usually repeats the tool's refusal: show it once, as the reason
        first_clause = _norm(st.reason).split(":")[0]
        body = "" if first_clause and first_clause in _norm(answer.text) else answer.text
        return CardModel("refusal", (st.tone, st.chip), f"Unit {unit}" if unit else None, st.reason,
                         body=body, warning=answer.warning, details=details)
    return CardModel("verdict", (st.tone, st.chip), fmt.unit_period(result), st.reason, st.note,
                     fmt.tiles(result), answer.text, answer.warning, details, in_range=st.in_range)


def plain_text(model: CardModel) -> str:
    """The card as text, for the window's transcript() (tests, copy)."""
    lines = []
    if model.chip:
        lines.append(f"[{model.chip[1]}]")
    if model.title:
        lines.append(model.title)
    if model.reason:
        lines.append(("✖ " if model.kind == "error" else "") + model.reason)
    if model.note:
        lines.append(model.note)
    if model.in_range:
        lines.append(model.in_range)
    lines += [f"{label}: {value}" + (f" ({note})" if note else "") for label, value, note in model.tiles]
    if model.body:
        lines.append(model.body)
    if model.warning:
        lines.append(f"⚠ {model.warning}")
    if model.details:
        lines.append(model.details)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# widgets
# ---------------------------------------------------------------------------
def forward_wheel(widget: tk.Misc, target: tk.Text):
    """Mouse wheel over a card scrolls the transcript (Windows sends it to the widget under the
    pointer, which would otherwise swallow it)."""
    def scroll(e):
        target.yview_scroll(int(-e.delta / 120) or (-1 if e.delta > 0 else 1), "units")
        return "break"
    widget.bind("<MouseWheel>", scroll)
    for child in widget.winfo_children():
        forward_wheel(child, target)


class Pill(tk.Canvas):
    """A rounded coloured label: the status chip."""

    def __init__(self, parent, text: str, colour: str, bg: str, min_width: int = 0):
        w = max(th.measure(parent, th.SECONDARY_BOLD, text) + 2 * th.M - 4, min_width)
        h = th.linespace(parent, th.SECONDARY_BOLD) + th.S
        super().__init__(parent, width=w, height=h, bg=bg, highlightthickness=0)
        r = h
        self.create_oval(0, 0, r, r, fill=colour, outline="")
        self.create_oval(w - r, 0, w, r, fill=colour, outline="")
        self.create_rectangle(r / 2, 0, w - r / 2, h, fill=colour, outline="")
        self.create_text(w / 2, h / 2, text=text, fill="white", font=th.SECONDARY_BOLD)
        self.text = text


class Strutted(tk.Frame):
    """A frame that takes the transcript's width (see the module docstring)."""

    def __init__(self, parent, **kw):
        super().__init__(parent, **kw)
        self.strut = tk.Frame(self, height=0, width=200, bg=kw.get("bg", th.BG))
        self.strut.pack(side=tk.TOP)

    def resize(self, width: int):
        self.strut.configure(width=max(width, 200))


class QuestionBubble(Strutted):
    def __init__(self, parent, question: str):
        super().__init__(parent, bg=th.BG)
        self.label = tk.Label(self, text=question, font=th.BODY, bg=th.ACCENT_LIGHT, fg=th.TEXT,
                              justify="left", anchor="w", padx=th.M - 4, pady=th.S + 2)
        self.label.pack(side=tk.RIGHT, pady=(th.S, th.XS))
        self.question = question

    def resize(self, width: int):
        super().resize(width)
        self.label.configure(wraplength=int(width * 0.65))


class AnswerCard(Strutted):
    def __init__(self, parent, model: CardModel):
        super().__init__(parent, bg=th.BG)
        self.model = model
        self.box = tk.Frame(self, bg=th.CARD, highlightthickness=1, highlightbackground=th.BORDER, highlightcolor=th.BORDER)
        self.box.pack(fill=tk.X, pady=(th.XS, th.S))
        inner = tk.Frame(self.box, bg=th.CARD)
        inner.pack(fill=tk.X, padx=th.CARD_PAD, pady=th.CARD_PAD)
        self.wrapped: list[tk.Label] = []

        def label(text, font, fg=th.TEXT, pady=(0, th.XS)):
            lb = tk.Label(inner, text=text, font=font, bg=th.CARD, fg=fg, justify="left", anchor="w")
            lb.pack(fill=tk.X, pady=pady)
            self.wrapped.append(lb)
            return lb

        self.chip = None
        if model.chip:
            tone, text = model.chip
            self.chip = Pill(inner, text, th.TONES[tone], th.CARD)
            self.chip.pack(anchor="w", pady=(0, th.S))
        if model.title:
            label(model.title, th.BODY, th.MUTED)
        if model.reason:
            big = model.kind == "verdict"
            label(model.reason, th.VERDICT if big else th.BODY,
                  th.FAIL if model.kind == "error" else th.TEXT, pady=(0, th.XS))
        if model.note:
            label(model.note, th.SECONDARY, th.WARN)
        if model.in_range:
            # the confirmed part of an unconfirmed verdict, in a light box so it stands out
            box = tk.Frame(inner, bg=th.ACCENT_LIGHT)
            box.pack(fill=tk.X, pady=(th.S, th.XS))
            tk.Label(box, text="Inside the training range", font=th.SECONDARY_BOLD, bg=th.ACCENT_LIGHT,
                     fg=th.ACCENT, anchor="w").pack(fill=tk.X, padx=th.S + 4, pady=(th.S, 0))
            lb = tk.Label(box, text=model.in_range, font=th.BODY_BOLD, bg=th.ACCENT_LIGHT, fg=th.TEXT,
                          justify="left", anchor="w")
            lb.pack(fill=tk.X, padx=th.S + 4)
            tk.Label(box, text="This describes the unit at its usual operating conditions, not at the new ones.",
                     font=th.SECONDARY, bg=th.ACCENT_LIGHT, fg=th.MUTED, justify="left",
                     anchor="w").pack(fill=tk.X, padx=th.S + 4, pady=(0, th.S))
            self.wrapped.append(lb)
            self.wrapped.append(box.winfo_children()[-1])
            self.in_range_box = box

        self.tiles: list[tuple[tk.Frame, tk.Label]] = []
        if model.tiles:
            row = tk.Frame(inner, bg=th.CARD)
            row.pack(fill=tk.X, pady=(th.S, th.XS))
            self.tile_row = row
            self.tile_columns = 0
            # the narrowest a tile may get: its value and its label on one line each
            self.tile_min = max(max(th.measure(self, th.VERDICT, v), th.measure(self, th.SECONDARY, n))
                                for n, v, _ in model.tiles) + 2 * (th.S + 4) + 2
            for name, value, note in model.tiles:
                tile = tk.Frame(row, bg=TILE_BG, highlightthickness=1, highlightbackground=th.BORDER, highlightcolor=th.BORDER)
                tk.Label(tile, text=name, font=th.SECONDARY, bg=TILE_BG, fg=th.MUTED,
                         anchor="w").pack(fill=tk.X, padx=th.S + 4, pady=(th.S + 2, 0))
                tk.Label(tile, text=value, font=th.VERDICT, bg=TILE_BG, fg=th.TEXT,
                         anchor="w").pack(fill=tk.X, padx=th.S + 4)
                n = tk.Label(tile, text=note, font=th.SECONDARY, bg=TILE_BG, fg=th.MUTED, anchor="w",
                             justify="left")
                n.pack(fill=tk.X, padx=th.S + 4, pady=(0, th.S + 2))
                self.tiles.append((tile, n))

        self.body = None
        if model.body:
            self.body = tk.Text(inner, wrap="word", font=th.BODY, relief="flat", bg=th.CARD, fg=th.TEXT,
                                height=1, width=1, borderwidth=0, highlightthickness=0, cursor="arrow")
            self.body.pack(fill=tk.X, pady=(th.S, 0))
            b = self.body
            b.tag_configure("bold", font=th.BODY_BOLD)
            b.tag_configure("code", font=th.MONO)
            b.tag_configure("heading", font=th.HEADING, spacing1=th.S)
            b.tag_configure("bullet", lmargin2=28)
            for chunk, tags in markdown_segments(model.body.strip()):
                b.insert("end", chunk, tags)
            if b.get("end-2c", "end-1c") == "\n":       # markdown_segments ends every line with one
                b.delete("end-2c", "end-1c")
            b.configure(state="disabled")
        if model.warning:
            label(f"⚠ {model.warning}", th.BODY_BOLD, th.WARN, pady=(th.S, 0))

        self.details_open = False
        self.details_frame = None
        if model.details:
            self.toggle = tk.Label(inner, text="▸ How this was computed", font=th.SECONDARY_BOLD,
                                   bg=th.CARD, fg=th.ACCENT, cursor="hand2", anchor="w")
            self.toggle.pack(fill=tk.X, pady=(th.S + 4, 0))
            self.toggle.bind("<Button-1>", lambda e: self.toggle_details())
            self.details_frame = tk.Frame(inner, bg=th.CARD)
            self.details_label = tk.Label(self.details_frame, text=model.details, font=th.SECONDARY,
                                          bg=th.CARD, fg=th.MUTED, justify="left", anchor="w")
            self.details_label.pack(fill=tk.X, pady=(th.XS, 0))
            self.wrapped.append(self.details_label)

    def toggle_details(self):
        self.details_open = not self.details_open
        if self.details_open:
            self.details_frame.pack(fill=tk.X)
        else:
            self.details_frame.pack_forget()
        self.toggle.configure(text=("▾" if self.details_open else "▸") + " How this was computed")

    def resize(self, width: int):
        super().resize(width)
        text_w = max(width - 2 * th.CARD_PAD - 4, 150)
        for lb in self.wrapped:
            lb.configure(wraplength=text_w)
        if self.tiles:
            cols = self.layout_tiles(text_w)
            tile_w = (text_w - th.S * (cols - 1)) // cols - 2 * (th.S + 4)
            for _, note in self.tiles:
                note.configure(wraplength=max(tile_w, 60))
        if self.body is not None:
            self.after_idle(self._fit_body)

    def layout_tiles(self, text_w: int) -> int:
        """Four tiles in a row when they fit, else 2 by 2, else one column. Returns the columns."""
        n = len(self.tiles)
        cols = next((c for c in (n, 2, 1) if c <= n and (text_w - th.S * (c - 1)) / c >= self.tile_min), 1)
        if cols != self.tile_columns:
            for i in range(4):
                self.tile_row.columnconfigure(i, weight=0, uniform="")
            for i, (tile, _) in enumerate(self.tiles):
                r, c = divmod(i, cols)
                tile.grid(row=r, column=c, sticky="nsew", padx=(0 if c == 0 else th.S, 0),
                          pady=(0 if r == 0 else th.S, 0))
            for c in range(cols):
                self.tile_row.columnconfigure(c, weight=1, uniform="tiles")
            self.tile_columns = cols
        return cols

    def _fit_body(self):
        """The body Text is as tall as its wrapped lines, so the outer transcript scrolls, not it."""
        if not self.body.winfo_exists():
            return
        self.body.update_idletasks()
        n = self.body.count("1.0", "end", "displaylines")
        n = n[0] if isinstance(n, tuple) else (n or 1)
        self.body.configure(height=max(n, 1))
