"""The connection to Gemini on Vertex AI.

google-genai is not in uv.lock, so it is imported only here and only when needed. Everything
else in copilot/ (tools, policies, tests) runs without it. Run with:

    uv run --locked --with google-genai==3.4.0 python -m copilot check-auth

Every request goes through _send(), which writes one line to llm/calls.jsonl (calllog.py):
the prompt, the exact model version Vertex AI reports, the date and the raw response.
"""
import time

from copilot import calllog
from copilot.config import Settings

SDK_PIN = "google-genai==3.4.0"      # every run command in the docs uses this; a test checks it


class LLMError(Exception):
    """Gemini could not be reached. The message says what to do."""


def make_client(settings: Settings):
    """A google-genai client for Vertex AI, logged in with Application Default Credentials."""
    try:
        from google import genai
    except ImportError as e:
        raise LLMError("google-genai is not installed in this run. Add --with google-genai==3.4.0 "
                       "to the uv run command.") from e
    import google.auth
    from google.auth.exceptions import DefaultCredentialsError
    try:
        credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    except DefaultCredentialsError as e:
        raise LLMError(f"No Google login found on this computer. Run:\n  {settings.login_command()}") from e
    return genai.Client(enterprise=True, project=settings.project, location=settings.location,
                        credentials=credentials)


def explain_error(e: Exception, settings: Settings) -> str:
    """A plain message for the errors a teammate is likely to hit during setup."""
    text = str(e)
    code = getattr(e, "code", None)
    if isinstance(e, LLMError):
        return text
    if code in (401, 403) or "PERMISSION_DENIED" in text or "Reauthentication" in text:
        return ("Google refused the request (permission). Check that the project owner gave your "
                "account the Service Account Token Creator role on the service account, and log in "
                f"again with:\n  {settings.login_command()}\nDetails: {text}")
    if code == 404 or "NOT_FOUND" in text:
        return (f"Model {settings.model} was not found in location {settings.location} of project "
                f"{settings.project}. Check COPILOT_MODEL and GOOGLE_CLOUD_LOCATION in .env, and that "
                f"the Vertex AI API is enabled in the project.\nDetails: {text}")
    if code == 429 or "RESOURCE_EXHAUSTED" in text:
        return f"Quota exceeded. Wait a minute and try again.\nDetails: {text}"
    return f"Gemini request failed: {type(e).__name__}: {text}"


def _send(settings: Settings, kind: str, request: dict, send):
    """Run send() (one SDK request) and log it, whether it answers or raises."""
    started, t0 = calllog.now(), time.perf_counter()
    try:
        response = send()
    except Exception as e:
        calllog.append(calllog.entry(kind, settings, SDK_PIN, request, started,
                                     time.perf_counter() - t0, error=e))
        raise
    calllog.append(calllog.entry(kind, settings, SDK_PIN, request, started,
                                 time.perf_counter() - t0, response=response))
    return response


class Reply:
    """What the model sent back: its text and the tool calls it asks for, in the SDK-free form
    agent.py uses. calls is a list of (id, name, args)."""

    def __init__(self, text: str, calls: list[tuple[str | None, str, dict]], usage: dict | None = None):
        self.text = text
        self.calls = calls
        self.usage = usage          # prompt / output / thinking / total tokens of this one request


def usage_of(response) -> dict | None:
    """Token counts Vertex AI reports for one request (thinking tokens are billed as output)."""
    u = getattr(response, "usage_metadata", None)
    if u is None:
        return None
    return {"prompt": u.prompt_token_count or 0, "output": u.candidates_token_count or 0,
            "thinking": u.thoughts_token_count or 0, "total": u.total_token_count or 0}


class GeminiConversation:
    """One conversation with Gemini. The SDK's Chat keeps the history, including the model's
    thought signatures, which must go back with every turn for function calling to work."""

    def __init__(self, settings: Settings, system_prompt: str, declarations: list[dict]):
        from google.genai import types
        self._types = types
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            tools=[types.Tool(function_declarations=[
                types.FunctionDeclaration(name=d["name"], description=d["description"],
                                          parameters_json_schema=d["parameters"])
                for d in declarations])],
            # we run the tools ourselves, so the SDK must not call anything on its own
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            thinking_config=types.ThinkingConfig(thinking_level=settings.thinking_level),
        )          # no temperature: gemini-3.8-flash ignores it
        # keep the client: if only the chat is kept, Python frees the client and it closes the connection
        self._client = make_client(settings)
        self._chat = self._client.chats.create(model=settings.model, config=config)
        self._settings = settings
        self._fixed = {"system_instruction": system_prompt, "tools": declarations,
                       "thinking_level": settings.thinking_level}

    def _send(self, kind: str, message):
        # the history the chat sends back with this turn, taken before the SDK adds the new turn
        request = {**self._fixed, "history": self._chat.get_history(curated=False), "message": message}
        return _send(self._settings, kind, request, lambda: self._chat.send_message(message))

    def _reply(self, response) -> Reply:
        parts = (response.candidates[0].content.parts or []) if response.candidates else []
        text = "".join(p.text for p in parts if p.text and not p.thought)
        calls = [(c.id, c.name, dict(c.args or {})) for c in (response.function_calls or [])]
        return Reply(text.strip(), calls, usage_of(response))

    def send_text(self, text: str) -> Reply:
        return self._reply(self._send("chat", text))

    def send_tool_results(self, results: list[tuple[tuple, dict]]) -> Reply:
        """results: ((id, name, args), tool result) for every call of the last reply, same order."""
        t = self._types
        parts = [t.Part(function_response=t.FunctionResponse(id=call_id, name=name, response=result))
                 for (call_id, name, _), result in results]
        return self._reply(self._send("tool_results", parts))


def plain_answer(settings: Settings, system_prompt: str, question: str) -> Reply:
    """One question to the same model with no tools and no data: the eval baseline."""
    from google.genai import types
    client = make_client(settings)
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        thinking_config=types.ThinkingConfig(thinking_level=settings.thinking_level))
    request = {"system_instruction": system_prompt, "thinking_level": settings.thinking_level,
               "message": question}
    response = _send(settings, "baseline", request, lambda: client.models.generate_content(
        model=settings.model, contents=question, config=config))
    return Reply((response.text or "").strip(), [], usage_of(response))


def check_auth(settings: Settings) -> dict:
    """One tiny request that proves the login, the permissions and the model all work."""
    client = make_client(settings)
    prompt = "Reply with the single word OK."
    response = _send(settings, "check_auth", {"message": prompt},
                     lambda: client.models.generate_content(model=settings.model, contents=prompt))
    return {"model": settings.model, "model_version": response.model_version, "project": settings.project, "location": settings.location,
            "service_account": settings.service_account, "reply": (response.text or "").strip()}
