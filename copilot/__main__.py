"""Run a copilot tool by hand and print its result as JSON.

    uv run python -m copilot                                  list the tools
    uv run python -m copilot unit_summary B
    uv run python -m copilot get_deviations B bucket=month
    uv run python -m copilot get_deviations B start=2020-10-01 end=2020-10-31
    uv run python -m copilot get_record B "2020-10-02"
    uv run python -m copilot explain_rule F6

    uv run --locked --with google-genai==3.4.0 python -m copilot check-auth   test the Gemini login
    uv run --locked --with google-genai==3.4.0 python -m copilot ask "How is unit B doing?" "Why?"
        asks each question in turn, in one conversation, so later ones can follow up
    uv run --locked --with google-genai==3.4.0 --with matplotlib python -m copilot ui   the window
    uv run --locked --with google-genai==3.4.0 python -m copilot eval --quick   offline eval, see eval_run.py
    uv run --locked python -m copilot hand-check   last full eval vs llm/hand_labels.csv, no LLM call

Plain values fill the parameters in order; name=value sets one by name.
Exit code 0 when the tool returns ok, 1 when it returns an error.
"""
import json
import sys

from copilot import registry


def parse(name: str, words: list[str]) -> dict:
    """['B', 'bucket=month'] -> {'unit': 'B', 'bucket': 'month'} for get_deviations."""
    order = list(registry.TOOLS[name][1]) if name in registry.TOOLS else []
    args, position = {}, 0
    for w in words:
        key, eq, value = w.partition("=")
        if eq and key in order:
            args[key] = value
        elif position < len(order):
            args[order[position]] = w
            position += 1
        else:
            args[f"extra_{position}"] = w          # call() reports it as a bad argument
            position += 1
    return args


def check_auth() -> int:
    from copilot import config, llm
    try:
        settings = config.load()
    except config.ConfigError as e:
        print(f"Setup problem: {e}")
        return 1
    try:
        result = llm.check_auth(settings)
    except Exception as e:                        # any failure becomes a message, not a traceback
        print(llm.explain_error(e, settings))
        return 1
    print(json.dumps(result, indent=2))
    print("Gemini login works.")
    return 0


def print_answer(a) -> None:
    print(f"\n=== Q: {a.question}")
    if a.error:
        print(f"ERROR: {a.error}")
        return
    print(a.text)
    if a.warning:
        print(f"\n{a.warning}")
    print("\n--- tools")
    for c in a.tool_calls:
        status = "ok" if c["ok"] else f"error: {c['error']}"
        print(f"  {c['name']}({json.dumps(c['args'])}) -> {status}")
    g = a.guard or {}
    print(f"--- number check: {'passed' if g.get('ok') else 'FAILED'}, {g.get('numbers_checked', 0)} numbers, "
          f"{g.get('dates_checked', 0)} dates{', rewritten once' if a.rewritten else ''}")
    earlier = " (from earlier in this conversation)" if a.sources_from_earlier else ""
    print(f"--- sources{earlier}: files {a.sources['files']}, rules {a.sources['rules']}")


def ask(questions: list[str], session=None) -> int:
    from copilot import agent
    session = session or agent.Session()
    failed = False
    for q in questions:
        a = session.ask(q)
        print_answer(a)
        failed |= bool(a.error)
    return 1 if failed else 0


def main(argv: list[str]) -> int:
    if argv[:1] == ["check-auth"]:
        return check_auth()
    if argv[:1] == ["ask"]:
        return ask(argv[1:])
    if argv[:1] == ["eval"]:
        from copilot import eval_run
        return eval_run.main(argv[1:])
    if argv[:1] == ["hand-check"]:
        from copilot import hand_check
        return hand_check.main(argv[1:])
    if argv[:1] == ["ui"]:
        from copilot import ui_tk
        ui_tk.main()
        return 0
    if not argv:
        for d in registry.declarations():
            params = d["parameters"]
            sig = ", ".join(p if p in params["required"] else f"[{p}]" for p in params["properties"])
            print(f"{d['name']}({sig})\n    {d['description']}\n")
        return 0
    name, words = argv[0], argv[1:]
    result = registry.call(name, parse(name, words))
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
