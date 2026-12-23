from google.adk.agents import Agent
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.genai import types
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from src.cabamodel.domain.models import AgentConfig

# Lighter model tried once when the primary model is missing (404) or the
# upstream keeps failing with a server error after the retries are spent.
FALLBACK_MODEL = "gemini-flash-lite-latest"

_RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
_FALLBACK_STATUS = frozenset({404, 500, 502, 503, 504})


def _status_code(exc: BaseException) -> int | None:
    """HTTP status carried by google-genai APIError (and ADK's subclasses), if any."""
    code = getattr(exc, "code", None)
    return code if isinstance(code, int) else None


def is_quota_error(exc: BaseException) -> bool:
    """True when the model API rejected the call for quota/rate reasons (429)."""
    return _status_code(exc) == 429


def _is_daily_quota(exc: BaseException) -> bool:
    """True when the per-day quota is spent: waiting a few seconds cannot help.

    Read from the structured `quotaId` in the error payload, e.g.
    "GenerateRequestsPerDayPerProjectPerModel-FreeTier".
    """
    return is_quota_error(exc) and "PerDay" in str(getattr(exc, "details", ""))


def is_transient_error(exc: BaseException) -> bool:
    """True for failures worth retrying: 429, 5xx, timeouts and dropped connections.

    Anything else (400 bad request, 401/403 bad key, 404 unknown model, bugs in
    our own code) fails fast - retrying it only burns quota and latency.
    """
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    if _is_daily_quota(exc):
        return False
    return _status_code(exc) in _RETRYABLE_STATUS


def _should_fall_back(exc: BaseException) -> bool:
    return _status_code(exc) in _FALLBACK_STATUS


# Exponential backoff for external model calls, transient errors only.
standard_retry = retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=4, max=10),
    retry=retry_if_exception(is_transient_error),
    reraise=True,
)


class AgentFactory:
    """Infrastructure-layer factory for creating ADK agents."""

    @staticmethod
    def create_agent(config: AgentConfig) -> Agent:
        """Instantiates a Google-ADK agent with domain configuration.

        Args:
            config: Domain-defined agent configuration.

        Returns:
            An initialized Google ADK Agent instance.
        """
        return Agent(
            name=config.name,
            model=config.model,
            description=config.description,
            instruction=config.instruction,
            tools=config.tools  # type: ignore[arg-type]  # list is invariant; domain Callables are a valid subset of ADK's broader tools union
        )


@standard_retry
async def _execute_agent(config: AgentConfig, message: str) -> str:
    """One agent run (retried on transient errors): fresh session, collect text parts."""
    session_service = InMemorySessionService()
    agent = AgentFactory.create_agent(config)

    runner = Runner(
        app_name="cabamodel_app",
        agent=agent,
        session_service=session_service,
        auto_create_session=True
    )

    content = types.Content(
        role='user',
        parts=[types.Part(text=message)]
    )

    full_response: list[str] = []

    async for event in runner.run_async(
        user_id="default_user",
        session_id="default_session",
        new_message=content
    ):
        if event.content and event.content.parts:
            for part in event.content.parts:
                if part.text:
                    full_response.append(part.text)

    result = "".join(full_response).strip()
    if not result:
        # Not a failure worth retrying/falling back over: the call succeeded,
        # the model just had nothing to say.
        return "Agent finished with no text output."
    return result


async def run_agent_async(config: AgentConfig, message: str) -> str:
    """Runs an agent through the ADK Runner and returns its text output.

    Transient upstream errors are retried with exponential backoff. If the
    primary model is unknown (404) or still failing with a 5xx, the run is
    attempted once more on FALLBACK_MODEL. Any error that survives is
    re-raised - it is never converted into a "successful" result string, so
    the HTTP layer can map it to a proper status code.
    """
    try:
        return await _execute_agent(config, message)
    except Exception as exc:
        if not _should_fall_back(exc) or config.model == FALLBACK_MODEL:
            raise
        fallback_config = config.model_copy(update={"model": FALLBACK_MODEL})
        return await _execute_agent(fallback_config, message)
