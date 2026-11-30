"""End-to-end delegation through the real ADK Runner, with the LLM faked.

Only the model is replaced (no API key or network): the Runner, the
function-calling loop, the FunctionTool wrapping of the supervisor's tools
and run_agent_async are all the production code paths.
"""

import asyncio
import inspect
from collections.abc import AsyncGenerator

import pytest
from google.adk.agents import Agent
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import errors, types

from src.cabamodel.application import supervisor_agent
from src.cabamodel.application.supervisor_agent import (
    ask_c4b4_agent,
    ask_temporal_agent,
    supervisor_config,
)
from src.cabamodel.domain.models import AgentConfig
from src.cabamodel.infrastructure import agent_service
from src.cabamodel.infrastructure.agent_service import run_agent_async


def _text(text: str) -> LlmResponse:
    return LlmResponse(content=types.Content(role="model", parts=[types.Part(text=text)]))


class _FakeSupervisorLlm(BaseLlm):
    """First turn: call ask_temporal_agent. Second turn: echo the tool result."""

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        last = llm_request.contents[-1]
        responses = [p.function_response for p in last.parts or [] if p.function_response]
        if responses:
            result = responses[0].response or {}
            yield _text(f"Supervisor relays: {result.get('result')}")
            return
        call = types.FunctionCall(name="ask_temporal_agent", args={"query": "what time is it?"})
        yield LlmResponse(
            content=types.Content(role="model", parts=[types.Part(function_call=call)])
        )


class _FakeTemporalLlm(BaseLlm):
    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        yield _text("It is 12:00 UTC.")


def _install_fake_models(monkeypatch, sub_agent_queries: list[str]) -> None:
    fakes = {
        supervisor_config.name: _FakeSupervisorLlm(model="fake-supervisor"),
        "Temporal_Tool_Agent": _FakeTemporalLlm(model="fake-temporal"),
    }

    def create_agent(config: AgentConfig) -> Agent:
        if config.name == "Temporal_Tool_Agent":
            sub_agent_queries.append(config.name)
        return Agent(
            name=config.name,
            model=fakes[config.name],
            description=config.description,
            instruction=config.instruction,
            tools=config.tools,
        )

    monkeypatch.setattr(agent_service.AgentFactory, "create_agent", staticmethod(create_agent))


def test_supervisor_delegates_to_sub_agent_and_uses_its_answer(monkeypatch):
    sub_agent_runs: list[str] = []
    _install_fake_models(monkeypatch, sub_agent_runs)

    result = asyncio.run(run_agent_async(supervisor_config, "What time is it?"))

    assert sub_agent_runs == ["Temporal_Tool_Agent"]
    assert "Supervisor relays: It is 12:00 UTC." in result


def test_supervisor_tools_are_async_so_they_do_not_block_the_event_loop():
    assert inspect.iscoroutinefunction(ask_temporal_agent)
    assert inspect.iscoroutinefunction(ask_c4b4_agent)


@pytest.mark.parametrize(
    "tool,expected_agent",
    [(ask_temporal_agent, "Temporal_Tool_Agent"), (ask_c4b4_agent, "C4B4_Assistant")],
)
def test_each_tool_routes_to_its_own_sub_agent(monkeypatch, tool, expected_agent):
    seen: list[tuple[str, str]] = []

    async def fake_run(config: AgentConfig, message: str) -> str:
        seen.append((config.name, message))
        return "sub-agent answer"

    monkeypatch.setattr(supervisor_agent, "run_agent_async", fake_run)

    assert asyncio.run(tool("q")) == "sub-agent answer"
    assert seen == [(expected_agent, "q")]


def test_failed_sub_agent_degrades_to_a_message_instead_of_raising(monkeypatch):
    async def failing_run(config: AgentConfig, message: str) -> str:
        raise errors.ServerError(503, {"error": {"code": 503, "message": "secret detail"}})

    monkeypatch.setattr(supervisor_agent, "run_agent_async", failing_run)

    result = asyncio.run(ask_temporal_agent("q"))

    assert result == "The Temporal_Tool_Agent sub-agent is unavailable right now."
    assert "secret detail" not in result
