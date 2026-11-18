"""Every colour, font and spacing of the copilot window, in one place.

The window uses plain Tk/ttk, not a theme library: a ttk theme is shared by every window of one
Tk root, so switching it here would also restyle Regression Studio when the copilot is opened
from it. Coloured surfaces are tk widgets with explicit colours; the few ttk widgets use styles
named Copilot.*, so the Studio's own TButton style (a global font) is never touched.
"""
import tkinter as tk
from tkinter import ttk

# ------------------------------------------------------------------ palette
HEADER_BG = "#1F2937"      # slate band
HEADER_FG = "#F9FAFB"
HEADER_MUTED = "#D1D5DB"   # subtitle on the slate band
HEADER_BUTTON = "#374151"  # buttons on the slate band
HEADER_BUTTON_HOVER = "#4B5563"
BG = "#F3F4F6"             # window background
CARD = "#FFFFFF"
BORDER = "#E5E7EB"
TEXT = "#111827"
MUTED = "#6B7280"          # secondary text
ACCENT = "#0F766E"         # teal: Ask button, focus, links
ACCENT_HOVER = "#115E59"
ACCENT_LIGHT = "#CCFBF1"   # the question bubble
GOOD = "#15803D"           # better than expected, no clear change
WARN = "#B45309"           # inconclusive, below expected
NONE = "#9CA3AF"           # no test data, n/a
NEUTRAL = "#4B6584"        # slate blue: no direction can be claimed (not a fault of the unit)
FAIL = "#B91C1C"           # failures only
TONES = {"good": GOOD, "warn": WARN, "neutral": NEUTRAL, "none": NONE, "fail": FAIL}

# ------------------------------------------------------------------ fonts
FAMILY = "Segoe UI"
TITLE = (FAMILY, 20, "bold")
VERDICT = (FAMILY, 15, "bold")
BODY = (FAMILY, 11)
BODY_BOLD = (FAMILY, 11, "bold")
HEADING = (FAMILY, 12, "bold")
SECONDARY = (FAMILY, 9)
SECONDARY_BOLD = (FAMILY, 9, "bold")
MONO = ("Consolas", 10)

# ------------------------------------------------------------------ spacing (px)
XS, S, M, L = 4, 8, 16, 24
CARD_PAD = 16

# ------------------------------------------------------------------ window
START_SIZE = "1280x820"
MIN_SIZE = (1080, 680)
PANEL_WIDTH = 260
BUTTON = "Copilot.TButton"


def measure(widget: tk.Misc, font: tuple, text: str) -> int:
    """Width of text in pixels. Uses the Tcl command directly instead of a tkinter.font.Font:
    a Font object deletes its Tcl font when garbage-collected, and if that happens on the worker
    thread, Tcl aborts the whole process (seen as Windows fatal exception 0x80000003)."""
    return int(widget.tk.call("font", "measure", font, "-displayof", widget, text))


def linespace(widget: tk.Misc, font: tuple) -> int:
    """Line height of a font in pixels, without a Font object (see measure)."""
    return int(widget.tk.call("font", "metrics", font, "-displayof", widget, "-linespace"))


def enable_dpi_awareness() -> None:
    """Sharp text on scaled Windows displays. Must run before the first Tk root is created;
    does nothing on other systems or when Windows refuses."""
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass


def configure(win: tk.Misc) -> ttk.Style:
    """Copilot.* ttk styles. Only named styles are changed, never the theme or a global style."""
    style = ttk.Style(win)
    style.configure(BUTTON, font=SECONDARY, padding=(S, XS))
    style.configure("Copilot.TEntry", padding=(S, 6))
    return style


def header_button(parent: tk.Misc, text: str, command) -> tk.Button:
    """A flat button for the slate header (tk, because vista-themed ttk buttons ignore colours)."""
    return tk.Button(parent, text=text, command=command, font=SECONDARY, fg=HEADER_FG, bg=HEADER_BUTTON,
                     activebackground=HEADER_BUTTON_HOVER, activeforeground=HEADER_FG,
                     disabledforeground=MUTED, relief="flat", bd=0, padx=M - 4, pady=XS + 2,
                     cursor="hand2", highlightthickness=0)


class BusyBar(tk.Canvas):
    """An indeterminate progress bar in the accent colour: a block sliding back and forth.
    (A ttk Progressbar on the Windows theme ignores colours.) Shown only while answering."""

    def __init__(self, parent, width: int = 140, height: int = 6, bg: str = BG):
        super().__init__(parent, width=width, height=height, bg=bg, highlightthickness=0)
        self.w, self.h = width, height
        self.create_rectangle(0, 0, width, height, fill=BORDER, outline="")
        self.block = self.create_rectangle(0, 0, width * 0.3, height, fill=ACCENT, outline="")
        self.pos, self.step, self.job = 0.0, 4.0, None

    @property
    def running(self) -> bool:
        return self.job is not None

    def start(self):
        if self.job is None:
            self._tick()

    def stop(self):
        if self.job is not None:
            self.after_cancel(self.job)
            self.job = None

    def _tick(self):
        size = self.w * 0.3
        self.pos += self.step
        if self.pos <= 0 or self.pos + size >= self.w:
            self.step = -self.step
            self.pos = max(0.0, min(self.pos, self.w - size))
        self.coords(self.block, self.pos, 0, self.pos + size, self.h)
        self.job = self.after(16, self._tick)


def accent_button(parent: tk.Misc, text: str, command) -> tk.Button:
    """The filled teal button (Ask)."""
    b = tk.Button(parent, text=text, command=command, font=BODY_BOLD, fg="white", bg=ACCENT,
                  activebackground=ACCENT_HOVER, activeforeground="white", disabledforeground="#E5E7EB",
                  relief="flat", bd=0, padx=M + 4, pady=6, cursor="hand2")
    return b
