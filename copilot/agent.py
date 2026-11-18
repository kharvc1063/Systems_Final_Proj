"""The copilot loop: question -> tool calls -> answer -> number check.

    session = Session()                       # one conversation, keeps context for follow-ups
    answer = session.ask("How is unit B doing?")

For each question:
  1. send the question
  2. while the model asks for tools (at most MAX_ROUNDS rounds per question): run each through
     registry.call() and send the results back, matched by call id and name
  3. check every number in the answer against the tool results of this session (guard.py)
  4. if the check fails, send guard.rewrite_request() once and check again; if it still fails,
     keep the answer and attach guard.warning_text()
Errors from Gemini (no login, permission, quota) come back as Answer.error, never as exceptions,
so the UI thread cannot crash.

Progress: ask(question, on_step=callback) calls callback(text) at each step ("Asking Gemini...",
"Calling assess_unit(B)...", "Checked 7 numbers and 2 dates"), for the window's status line. The
callback only reports: it cannot change the answer, and an exception inside it is ignored.
Without it (the default, and what the evaluation uses) nothing changes.

The model is reached through a conversation object with send_text() and send_tool_results()
(llm.GeminiConversation). Tests pass a scripted fake instead, so they need no network.
"""
import time
from dataclasses import dataclass, field

import load_field
from copilot import guard, policy, prompts, registry

MAX_ROUNDS = 6


class TooManyRounds(Exception):
    """The model kept asking for tools instead of answering."""


@dataclass
class Answer:
    question: str
    text: str = ""
    warning: str | None = None          # set when numbers stayed unverified after the rewrite
    error: str | None = None            # set when no answer could be produced
    tool_calls: list[dict] = field(default_factory=list)   # name, args, ok, error code
    sources: dict = field(default_factory=lambda: {"files": [], "rules": [], "timestamps": []})
    guard: dict | None = None           # the final number check
    rewritten: bool = False             # the number check asked for one rewrite
    sources_from_earlier: bool = False  # no tool ran for this answer: sources of earlier questions
    tool_results: list[dict] = field(default_factory=list)  # raw results of this turn, for checks.py
    latency_s: float | None = None      # seconds from question to answer
    tokens: dict | None = None          # prompt / output / total tokens, when the model reports them


class Session:
    def __init__(self, conversation=None):
        """conversation: anything with send_text() and send_tool_results(). None means Gemini,
        created on the first question so that building a Session never touches the network."""
        self._conversation = conversation
        self.results: list[dict] = []    # every tool result so far: the guard's allowed numbers
        self.call_args: list[dict] = []  # every tool call's arguments (a date the model asked for)
        self.questions: list[str] = []
        self.sources = {"files": [], "rules": [], "timestamps": []}   # of the whole session
        self._on_step = None                 # set for the length of one ask()

    def _step(self, text: str):
        if self._on_step is not None:
            try:
                self._on_step(text)
            except Exception:                # a progress display must never break an answer
                pass

    def _connect(self):
        if self._conversation is None:
            from copilot import config, llm
            self._settings = config.load()
            self._conversation = llm.GeminiConversation(self._settings, prompts.system_prompt(),
                                                        registry.declarations())
        return self._conversation

    def _run_tools(self, reply, answer: Answer, budget: list[int]):
        """Runs tool rounds until the model answers in text. budget[0] counts the rounds left."""
        conv = self._connect()
        while reply.calls:
            if budget[0] == 0:
                raise TooManyRounds(f"The model kept asking for tools after {MAX_ROUNDS} rounds without "
                                    "answering. Try a more specific question.")
            budget[0] -= 1
            results = []
            for call in reply.calls:
                _, name, args = call
                self._step(f"Calling {step_call(name, args)}...")
                result = registry.call(name, args)
                results.append((call, result))
                self.results.append(result)
                self.call_args.append(args)
                answer.tool_results.append(result)
                answer.tool_calls.append({"name": name, "args": args, "ok": result["ok"],
                                          "error": None if result["ok"] else result["error"]["code"]})
                _merge(answer.sources, result["sources"])
                _merge(self.sources, result["sources"])
            self._step("Sending tool results to Gemini...")
            reply = _count(answer, conv.send_tool_results(results))
        return reply

    def ask(self, question: str, on_step=None) -> Answer:
        """on_step: optional callback(text) for progress messages (see the module docstring)."""
        started = time.monotonic()
        self._on_step = on_step
        try:
            answer = self._ask(question)
        finally:
            self._on_step = None
        answer.latency_s = round(time.monotonic() - started, 2)
        return answer

    def _ask(self, question: str) -> Answer:
        answer = Answer(question=question)
        self.questions.append(question)
        budget = [MAX_ROUNDS]
        try:
            conv = self._connect()
            self._step("Asking Gemini...")
            reply = self._run_tools(_count(answer, conv.send_text(question)), answer, budget)
            check = self._check(reply.text)
            self._step(_checked(check))
            if not check["ok"]:
                answer.rewritten = True
                self._step(f"Asking for a rewrite: {len(check['unsupported'])} number(s) not in the tool results...")
                reply = self._run_tools(
                    _count(answer, conv.send_text(guard.rewrite_request(check["unsupported"]))), answer, budget)
                check = self._check(reply.text)
                self._step(_checked(check))
                if not check["ok"]:
                    answer.warning = guard.warning_text(check["unsupported"])
        except Exception as e:                     # login, network, quota, runaway tool loop
            answer.error = _explain(e, getattr(self, "_settings", None))
            return answer
        answer.text, answer.guard = reply.text, check
        quotes_data = check["numbers_checked"] or check["dates_checked"]
        if not answer.tool_calls and self.results and quotes_data:
            # the answer reuses numbers fetched for earlier questions: show where those came from
            answer.sources = {k: list(v) for k, v in self.sources.items()}
            answer.sources_from_earlier = True
        if not reply.text:
            answer.error = "The model returned an empty answer. Try asking again."
        return answer

    def _check(self, text: str) -> dict:
        # the thresholds and the test-period start appear in the system prompt, so they may be quoted
        prompt_facts = {**policy.THRESHOLDS, "test_period_from": load_field.TEST_FROM}
        return guard.check_answer(text, self.results + self.call_args + [prompt_facts],
                                  "\n".join(self.questions))


def step_call(name: str, args: dict) -> str:
    """'assess_unit(B)', 'get_deviations(B, start=2020-10-01)' for the progress line."""
    shown = [str(args["unit"])] if "unit" in args else []
    shown += [f"{k}={v}" for k, v in args.items() if k != "unit"]
    return f"{name}({', '.join(shown)})"


def _checked(check: dict) -> str:
    n, d = check["numbers_checked"], check.get("dates_checked", 0)
    return f"Checked {n} number{'' if n == 1 else 's'} and {d} date{'' if d == 1 else 's'}"


def _count(answer: Answer, reply):
    """Adds one request's token counts to the answer. Fakes in tests have no usage: tokens stay None."""
    usage = getattr(reply, "usage", None)
    if usage:
        answer.tokens = answer.tokens or {k: 0 for k in usage}
        for k, v in usage.items():
            answer.tokens[k] = answer.tokens.get(k, 0) + v
    return reply


def _merge(into: dict, sources: dict):
    for key in ("files", "rules", "timestamps"):
        for item in sources.get(key, []):
            if item not in into[key]:
                into[key].append(item)


def _explain(e: Exception, settings) -> str:
    from copilot import config, llm
    if isinstance(e, TooManyRounds):
        return str(e)
    if isinstance(e, config.ConfigError):
        return f"Setup problem: {e}"
    if settings is None:
        return f"{type(e).__name__}: {e}"
    return llm.explain_error(e, settings)
