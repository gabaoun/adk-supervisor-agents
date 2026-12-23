import asyncio
from types import SimpleNamespace

import pytest
from google.genai import errors

from src.cabamodel.domain.models import AgentConfig
from src.cabamodel.infrastructure import agent_service
from src.cabamodel.infrastructure.agent_service import (
    FALLBACK_MODEL,
    is_quota_error,
    is_transient_error,
    run_agent_async,
)


def _api_error(code: int) -> errors.APIError:
    cls = errors.ServerError if code >= 500 else errors.ClientError
    return cls(code, {"error": {"code": code, "message": "upstream", "status": "X"}})


def _config(model: str = "gemini-flash-latest") -> AgentConfig:
    return AgentConfig(
        name="retry_agent",
        model=model,
        description="A sufficiently long description for the agent.",
        instruction="A sufficiently long instruction for the agent to follow.",
    )


@pytest.fixture(autouse=True)
def _no_backoff_sleep(monkeypatch):
    """Keep tenacity's real retry loop but skip the 4-10s waits between attempts."""
    async def _instant(_seconds: float) -> None:
        return None

    monkeypatch.setattr(agent_service._execute_agent.retry, "sleep", _instant)


class _ScriptedRunner:
    """Stands in for google.adk.runners.Runner.

    `script` maps a model name to a list of outcomes consumed one per run: an
    Exception is raised, a list of strings is streamed as text events.
    `calls` records the model used by every run.
    """

    def __init__(self, script, calls, agent, **_kwargs):
        self._outcome = script[agent.model].pop(0)
        calls.append(agent.model)

    def run_async(self, **_kwargs):
        outcome = self._outcome

        async def _gen():
            if isinstance(outcome, Exception):
                raise outcome
            for text in outcome:
                yield SimpleNamespace(content=SimpleNamespace(parts=[SimpleNamespace(text=text)]))

        return _gen()


def _install(monkeypatch, script):
    calls: list[str] = []
    monkeypatch.setattr(
        agent_service,
        "Runner",
        lambda **kwargs: _ScriptedRunner(script, calls, **kwargs),
    )
    return calls


def test_joins_streamed_text_parts(monkeypatch):
    _install(monkeypatch, {"gemini-flash-latest": [["It is ", "14:32."]]})

    assert asyncio.run(run_agent_async(_config(), "What time is it?")) == "It is 14:32."


def test_reports_when_no_text_was_produced(monkeypatch):
    _install(monkeypatch, {"gemini-flash-latest": [[]]})

    assert asyncio.run(run_agent_async(_config(), "...")) == "Agent finished with no text output."


@pytest.mark.parametrize(
    "exc",
    [_api_error(429), _api_error(503), TimeoutError("read timeout"), ConnectionError("reset")],
)
def test_transient_error_is_retried_then_succeeds(monkeypatch, exc):
    calls = _install(monkeypatch, {"gemini-flash-latest": [exc, ["recovered"]]})

    assert asyncio.run(run_agent_async(_config(), "hi")) == "recovered"
    assert calls == ["gemini-flash-latest", "gemini-flash-latest"]


@pytest.mark.parametrize("exc", [_api_error(400), _api_error(403), ValueError("bug in our code")])
def test_non_transient_error_fails_fast_and_is_reraised(monkeypatch, exc):
    calls = _install(monkeypatch, {"gemini-flash-latest": [exc]})

    with pytest.raises(type(exc)):
        asyncio.run(run_agent_async(_config(), "hi"))
    assert calls == ["gemini-flash-latest"]


def test_quota_exhaustion_is_reraised_after_three_attempts_without_fallback(monkeypatch):
    calls = _install(monkeypatch, {"gemini-flash-latest": [_api_error(429)] * 3})

    with pytest.raises(errors.ClientError) as info:
        asyncio.run(run_agent_async(_config(), "hi"))
    assert is_quota_error(info.value)
    assert calls == ["gemini-flash-latest"] * 3


def test_unknown_model_falls_back_to_lighter_model(monkeypatch):
    calls = _install(
        monkeypatch,
        {"gemini-flash-latest": [_api_error(404)], FALLBACK_MODEL: [["from fallback"]]},
    )

    assert asyncio.run(run_agent_async(_config(), "hi")) == "from fallback"
    assert calls == ["gemini-flash-latest", FALLBACK_MODEL]


def test_persistent_server_error_falls_back_after_retries(monkeypatch):
    calls = _install(
        monkeypatch,
        {"gemini-flash-latest": [_api_error(503)] * 3, FALLBACK_MODEL: [["from fallback"]]},
    )

    assert asyncio.run(run_agent_async(_config(), "hi")) == "from fallback"
    assert calls == ["gemini-flash-latest"] * 3 + [FALLBACK_MODEL]


def test_fallback_failure_is_reraised(monkeypatch):
    _install(
        monkeypatch,
        {"gemini-flash-latest": [_api_error(404)], FALLBACK_MODEL: [_api_error(404)]},
    )

    with pytest.raises(errors.ClientError):
        asyncio.run(run_agent_async(_config(), "hi"))


def test_no_fallback_when_already_on_fallback_model(monkeypatch):
    calls = _install(monkeypatch, {FALLBACK_MODEL: [_api_error(404)]})

    with pytest.raises(errors.ClientError):
        asyncio.run(run_agent_async(_config(model=FALLBACK_MODEL), "hi"))
    assert calls == [FALLBACK_MODEL]


def test_error_classification_does_not_rely_on_message_text():
    # A message that merely mentions "500" or "429" must not be treated as transient.
    assert not is_transient_error(ValueError("limit is 500 tokens, got 429"))
    assert not is_quota_error(ValueError("429"))


def test_spent_daily_quota_is_not_retried(monkeypatch):
    violation = {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}
    exc = errors.ClientError(
        429, {"error": {"code": 429, "status": "X", "details": [{"violations": [violation]}]}}
    )
    calls = _install(monkeypatch, {"gemini-flash-latest": [exc]})

    with pytest.raises(errors.ClientError):
        asyncio.run(run_agent_async(_config(), "hi"))

    assert calls == ["gemini-flash-latest"]
