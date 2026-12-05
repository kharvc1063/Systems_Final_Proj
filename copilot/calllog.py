"""Every request sent to the LLM, one JSON object per line in llm/calls.jsonl.

The course asks for every LLM call behind a reported number: prompt, provider, exact model
version, date and raw response. llm.py calls append() once per request, after the response
arrives (or after the request fails), so the file holds every chat turn, every tool-result turn,
every no-tools baseline question and every check-auth ping.

One line holds:
  call_id, time_utc, latency_s   when the request was sent and how long it took
  provider, sdk, location        Google Vertex AI, the google-genai pin, the Vertex AI location
  model_requested                the model name sent (COPILOT_MODEL)
  model_version                  the exact version Vertex AI says answered (response.model_version)
  response_id                    Vertex AI's id for the response
  kind                           chat, tool_results, baseline or check_auth
  context                        who asked: {"source": "eval", "run_id", "case", "turn"} during an
                                 eval (set by eval_run.py), {} for the window and the terminal
  request                        everything sent: system instruction, tool declarations, thinking
                                 level, the history the chat sends back with the turn, and the new
                                 message
  raw_response                   the whole response as Vertex AI returned it (SDK model_dump)
  error                          the exception text when the request failed, otherwise null

Logging is never fatal: a failed write prints one line and the answer goes on. A lock keeps the
lines whole when the window's worker thread and the main thread write at the same time.
The file is committed (not under results/), so it ships in the zip.
"""
import json
import threading
import uuid
from datetime import datetime, timezone

import common

LOG_PATH = common.ROOT / "llm" / "calls.jsonl"
PROVIDER = "Google Vertex AI"
_lock = threading.Lock()
_context: dict = {}


def set_context(**fields) -> None:
    """Tag the next calls (eval_run.py: run_id, case, turn). No arguments clears the tag."""
    _context.clear()
    _context.update(fields)


def to_json(obj):
    """SDK objects (pydantic models) to plain JSON values; bytes become base64 in mode="json"."""
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json", exclude_none=True)
    if isinstance(obj, (list, tuple)):
        return [to_json(o) for o in obj]
    if isinstance(obj, dict):
        return {k: to_json(v) for k, v in obj.items()}
    return obj


def entry(kind: str, settings, sdk: str, request: dict, started: datetime, latency_s: float,
          response=None, error: Exception | None = None) -> dict:
    return {
        "call_id": uuid.uuid4().hex,
        "time_utc": started.isoformat(timespec="milliseconds"),
        "latency_s": round(latency_s, 3),
        "provider": PROVIDER,
        "sdk": sdk,
        "location": settings.location,
        "model_requested": settings.model,
        "model_version": getattr(response, "model_version", None),
        "response_id": getattr(response, "response_id", None),
        "kind": kind,
        "context": dict(_context),
        "request": to_json(request),
        "raw_response": to_json(response) if response is not None else None,
        "error": f"{type(error).__name__}: {error}" if error is not None else None,
    }


def append(record: dict, path=None) -> None:
    path = path or LOG_PATH
    try:
        line = json.dumps(record, ensure_ascii=False, default=str)
        with _lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
    except Exception as e:                       # the answer matters more than its log line
        print(f"Could not write the LLM call log: {type(e).__name__}: {e}")


def now() -> datetime:
    return datetime.now(timezone.utc)
