"""Tests for copilot/registry.py and the CLI (python -m copilot). No LLM involved.

    uv run --with pytest python -m pytest tests/ -v
"""
import inspect
import json

import pytest

from copilot import __main__ as cli
from copilot import registry, tools


def test_every_public_tool_is_registered():
    """A tool added to tools.py but not to the registry would be invisible to the LLM."""
    public = {name for name, fn in vars(tools).items()
              if inspect.isfunction(fn) and hasattr(fn, "__wrapped__")}     # the @tool functions
    assert public == set(registry.TOOLS)


@pytest.mark.parametrize("name", list(registry.TOOLS))
def test_schema_matches_signature(name):
    """The schema the LLM sees has exactly the function's parameters, and the same required ones."""
    fn, props = registry.TOOLS[name]
    params = inspect.signature(fn).parameters
    assert list(props) == list(params)
    decl = next(d for d in registry.declarations() if d["name"] == name)
    assert decl["parameters"]["required"] == [p for p, v in params.items() if v.default is v.empty]
    assert decl["description"]
    for spec in props.values():
        assert spec["type"] in ("string", "number") and spec["description"]


def test_declarations_are_json():
    json.dumps(registry.declarations())


def test_call_matches_direct():
    assert registry.call("unit_summary", {"unit": "B"}) == tools.unit_summary("B")
    assert registry.call("get_deviations", {"unit": "B", "bucket": "month"}) == \
        tools.get_deviations("B", bucket="month")
    assert registry.call("list_units") == tools.list_units()


@pytest.mark.parametrize("name, args, code", [
    ("delete_everything", {}, "unknown_tool"),
    ("unit_summary", {}, "bad_argument"),
    ("unit_summary", {"unit": ""}, "bad_argument"),
    ("unit_summary", {"unit": "B", "verbose": True}, "bad_argument"),
    ("get_record", {"unit": "B"}, "bad_argument"),
])
def test_call_bad_requests(name, args, code):
    r = registry.call(name, args)
    assert r["ok"] is False and r["error"]["code"] == code


def test_cli_parses_positional_and_named():
    assert cli.parse("get_deviations", ["B", "bucket=month", "start=2020-10-01"]) == \
        {"unit": "B", "bucket": "month", "start": "2020-10-01"}
    assert cli.parse("get_record", ["B", "2020-10-02"]) == {"unit": "B", "timestamp": "2020-10-02"}


def test_cli_output_and_exit_code(capsys):
    assert cli.main(["unit_summary", "B"]) == 0
    assert json.loads(capsys.readouterr().out) == tools.unit_summary("B")
    assert cli.main(["unit_summary", "D"]) == 1
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "no_test_records"


def test_cli_lists_tools(capsys):
    assert cli.main([]) == 0
    out = capsys.readouterr().out
    assert all(name in out for name in registry.TOOLS)
