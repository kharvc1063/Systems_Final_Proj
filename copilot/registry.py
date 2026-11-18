"""The tool catalogue: name -> function and its parameter schema.

Phase 4 hands declarations() to Gemini as function declarations and runs the model's
function calls through call(). The CLI (python -m copilot) uses the same call(), so what
you test by hand is what the LLM gets.

Each tool's description is its docstring, so the text the LLM reads is the text in the code.
"""
import inspect

from copilot import data, tools

UNIT = {"type": "string", "enum": list(data.UNITS), "description": "Field unit, A to E."}
DATE = "YYYY-MM-DD or YYYY-MM-DD HH:MM, plant time."

TOOLS = {
    "list_units": (tools.list_units, {}),
    "unit_summary": (tools.unit_summary, {"unit": UNIT}),
    "get_deviations": (tools.get_deviations, {
        "unit": UNIT,
        "start": {"type": "string", "description": f"First date to include, optional. {DATE}"},
        "end": {"type": "string", "description": f"Last date to include, optional. {DATE}"},
        "bucket": {"type": "string", "enum": list(tools.BUCKETS),
                   "description": "Average per week or month instead of one row per record, optional."},
    }),
    "get_record": (tools.get_record, {
        "unit": UNIT,
        "timestamp": {"type": "string",
                      "description": f"{DATE} A date alone returns every record of that day."},
    }),
    "compare_methods": (tools.compare_methods, {"unit": UNIT}),
    "assess_unit": (tools.assess_unit, {
        "unit": UNIT,
        "start": {"type": "string", "description": f"First date to include, optional. {DATE}"},
        "end": {"type": "string", "description": f"Last date to include, optional. {DATE}"},
        "bucket": {"type": "string", "enum": list(tools.BUCKETS),
                   "description": "A verdict per week or month instead of one for the whole window, optional."},
    }),
    "predict_efficiency": (tools.predict_efficiency, {
        "unit": UNIT,
        "speed_rpm": {"type": "number", "description": "Shaft speed in rpm."},
        "flow_acfm": {"type": "number", "description": "Actual inlet flow in acfm."},
        "head_ft_lbf_lbm": {"type": "number", "description": "Polytropic head in ft-lbf/lbm, optional."},
    }),
    "find_flow_for_efficiency": (tools.find_flow_for_efficiency, {
        "unit": UNIT,
        "speed_rpm": {"type": "number", "description": "Shaft speed in rpm, held fixed."},
        "target_eff_pct": {"type": "number",
                           "description": "Target efficiency in percent, e.g. 76.5. Give this or change."},
        "change": {"type": "number",
                   "description": "Change from the starting efficiency, negative to reduce. Give this or "
                                  "target_eff_pct, with change_unit."},
        "change_unit": {"type": "string", "enum": list(tools.CHANGE_UNITS),
                        "description": "percent: relative change (20% lower is change=-20). pp: percentage points."},
        "from_flow_acfm": {"type": "number",
                           "description": "Starting flow in acfm, optional. Default: the flow of the best "
                                          "predicted efficiency at this speed."},
        "head_ft_lbf_lbm": {"type": "number", "description": "Polytropic head in ft-lbf/lbm, optional."},
    }),
    "explain_rule": (tools.explain_rule, {
        "rule_id": {"type": "string", "enum": list(tools.RULE_IDS), "description": "Loader rule, F1 to F7."},
    }),
}


def _required(fn) -> list[str]:
    """Parameters without a default value."""
    return [name for name, p in inspect.signature(fn).parameters.items() if p.default is p.empty]


def declarations() -> list[dict]:
    """One function declaration per tool: name, description, JSON schema of the parameters."""
    out = []
    for name, (fn, props) in TOOLS.items():
        out.append({
            "name": name,
            "description": " ".join(inspect.getdoc(fn).split()),
            "parameters": {"type": "object", "properties": props, "required": _required(fn)},
        })
    return out


def call(name: str, args: dict | None = None) -> dict:
    """Runs one tool by name. Bad names and arguments come back as error results, never exceptions,
    because the arguments come from the LLM."""
    if name not in TOOLS:
        return tools.fail("unknown_tool", f"no tool named {name!r}. Tools are {', '.join(TOOLS)}.")
    fn, props = TOOLS[name]
    args = dict(args or {})
    unexpected = sorted(set(args) - set(props))
    if unexpected:
        return tools.fail("bad_argument", f"{name} does not take {', '.join(unexpected)}. "
                                          f"It takes {', '.join(props) or 'no arguments'}.")
    missing = [p for p in _required(fn) if args.get(p) in (None, "")]
    if missing:
        return tools.fail("bad_argument", f"{name} needs {', '.join(missing)}.")
    return fn(**args)
