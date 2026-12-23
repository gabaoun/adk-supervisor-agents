import logging

from src.cabamodel.application.c4b4_bot import c4b4_config
from src.cabamodel.application.temporal_agent import temporal_config
from src.cabamodel.domain.models import AgentConfig
from src.cabamodel.infrastructure.agent_service import run_agent_async

logger = logging.getLogger(__name__)

# Delegation is "agent as a tool": the supervisor model decides (via Gemini
# function calling) whether to call these tools; each tool runs a full,
# separate sub-agent through the same Runner/retry/fallback path and hands
# its text back to the supervisor, which writes the final answer.
#
# The tools are async so ADK awaits them on the server's event loop instead
# of blocking it while a sub-agent waits on the network.


async def _delegate(config: AgentConfig, query: str) -> str:
    try:
        return await run_agent_async(config, query)
    except Exception:
        # A failed sub-agent should degrade the answer, not fail the whole
        # supervisor turn (which would retry and re-run every delegation).
        logger.exception("Sub-agent %s failed", config.name)
        return f"The {config.name} sub-agent is unavailable right now."


async def ask_temporal_agent(query: str) -> str:
    """
    Delegates time, date, and schedule related queries to the Temporal Agent.
    Use this tool when the user asks about the current time, day, or date.

    Args:
        query: The specific question to ask the Temporal Agent.
    """
    return await _delegate(temporal_config, query)


async def ask_c4b4_agent(query: str) -> str:
    """
    Delegates community support and operational queries to the C4B4 Agent.
    Use this tool when the user asks for community help, platform operations, or C4B4 specific knowledge.

    Args:
        query: The specific question to ask the C4B4 Agent.
    """
    return await _delegate(c4b4_config, query)


supervisor_config = AgentConfig(
    name="Supervisor_Agent",
    # gemini-1.5-* models are retired; the previous "gemini-1.5-pro" primary
    # (and "gemini-1.5-flash" fallback) can only answer 404.
    model="gemini-3.5-flash-lite",
    description="The main intelligent routing agent that delegates tasks to specialized sub-agents.",
    instruction="""You are the master Supervisor Agent. Your job is to understand the user's request
    and decide which sub-agent is best suited to handle it. You have access to tools that can invoke
    the Temporal Agent (for time/date queries) and the C4B4 Agent (for community/support queries).
    If a query requires both, you can call both tools. Synthesize the final answer based on the responses
    from the sub-agents. Do not attempt to answer temporal or community questions yourself without
    using the appropriate tool first.""",
    tools=[ask_temporal_agent, ask_c4b4_agent]
)
