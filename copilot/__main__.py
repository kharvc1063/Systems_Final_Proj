"""Run a copilot tool by hand and print its result as JSON.

    uv run python -m copilot                                  list the tools
    uv run python -m copilot unit_summary B
    uv run python -m copilot get_deviations B bucket=month
    uv run python -m copilot get_deviations B start=2020-10-01 end=2020-10-31
    uv run python -m copilot get_record B "2020-10-02"
    uv run python -m copilot explain_rule F6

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


def main(argv: list[str]) -> int:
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
