import asyncio
import logging
import os
import time
from collections import defaultdict
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.cabamodel.application.supervisor_agent import supervisor_config
from src.cabamodel.infrastructure.agent_service import is_quota_error, run_agent_async

logger = logging.getLogger(__name__)

QUOTA_RETRY_AFTER_SECONDS = 60
# Retries and fallback can add up to minutes when the model is overloaded; a
# visitor should get an answer or a clear error well before that.
CHAT_TIMEOUT_SECONDS = float(os.getenv("CHAT_TIMEOUT_SECONDS", "45"))

app = FastAPI(
    title="ADK Supervisor Agents API",
    description="REST interface for Gemini-Native agent orchestration (Level 2 Multi-Agent)",
    version="1.0.0"
)

_STATIC_DIR = Path(__file__).parent / "static"
app.mount("/ui", StaticFiles(directory=_STATIC_DIR, html=True), name="ui")

# In-memory per-IP sliding-window limiter for /chat. This is a public demo
# backed by a real Gemini API key/quota, so it needs a cheap guard against
# a single caller burning the quota. Single-process, resets on restart -
# acceptable for a free-tier demo deployment, not meant for production scale.
RATE_LIMIT_PER_HOUR = int(os.getenv("CHAT_RATE_LIMIT_PER_HOUR", "5"))
# Number of reverse proxies in front of the app that APPEND to X-Forwarded-For.
# 0 = no proxy: key on the socket address and ignore the header entirely.
TRUSTED_PROXY_HOPS = int(os.getenv("TRUSTED_PROXY_HOPS", "0"))
_RATE_LIMIT_WINDOW_SECONDS = 3600
_request_log: dict[str, list[float]] = defaultdict(list)


def _client_id(request: Request) -> str:
    # Behind a reverse proxy (Render) the socket address is the proxy's, so
    # every visitor would share one bucket. X-Forwarded-For fixes that, but
    # only its RIGHTMOST entries are trustworthy: Render appends to whatever
    # header the client sent instead of replacing it, so the first entry is
    # attacker-controlled and keying on it lets anyone dodge the limit by
    # sending a fresh fake IP per request. With N trusted proxies, the entry
    # N positions from the right is the address the outermost proxy saw.
    socket_ip = request.client.host if request.client else "unknown"
    if TRUSTED_PROXY_HOPS <= 0:
        return socket_ip
    forwarded = [
        hop.strip()
        for header in request.headers.getlist("x-forwarded-for")
        for hop in header.split(",")
        if hop.strip()
    ]
    if len(forwarded) < TRUSTED_PROXY_HOPS:
        return socket_ip
    return forwarded[-TRUSTED_PROXY_HOPS]


def _evict_idle_clients(window_start: float) -> None:
    """Drop clients with no request inside the window so the dict cannot grow unbounded."""
    for key in [k for k, ts in _request_log.items() if not ts or ts[-1] <= window_start]:
        del _request_log[key]


def _check_rate_limit(client_id: str, now: float | None = None) -> None:
    now = time.time() if now is None else now
    window_start = now - _RATE_LIMIT_WINDOW_SECONDS
    _evict_idle_clients(window_start)
    recent = [t for t in _request_log.get(client_id, []) if t > window_start]
    if len(recent) >= RATE_LIMIT_PER_HOUR:
        _request_log[client_id] = recent
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded: max {RATE_LIMIT_PER_HOUR} requests/hour on this demo endpoint.",
        )
    recent.append(now)
    _request_log[client_id] = recent


class ChatRequest(BaseModel):
    # Bounds the token cost (and Gemini quota burn) a single request can push
    # through the LLM - the rate limiter caps request count, this caps size.
    message: str = Field(..., min_length=1, max_length=2000)
    agent_type: str = "supervisor"  # Maintained for backward compatibility, but ignored

class ChatResponse(BaseModel):
    response: str
    agent_name: str

@app.get("/")
async def root() -> dict[str, str]:
    return {"message": "ADK Supervisor Agents API is running", "docs": "/docs", "ui": "/ui"}

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest, http_request: Request) -> ChatResponse:
    """
    Sends a message to the Supervisor Agent (Level 2) and returns the response.
    """
    client_id = _client_id(http_request)
    _check_rate_limit(client_id)

    try:
        # Route directly to the Supervisor - it decides which sub-agent to invoke
        response = await asyncio.wait_for(
            run_agent_async(supervisor_config, request.message), CHAT_TIMEOUT_SECONDS
        )

        return ChatResponse(
            response=response,
            agent_name=supervisor_config.name
        )
    except TimeoutError:
        logger.warning("Agent run exceeded %s seconds", CHAT_TIMEOUT_SECONDS)
        raise HTTPException(
            status_code=504,
            detail="The model is taking too long to answer. Please try again in a minute.",
        ) from None
    except Exception as exc:
        # Final boundary. The raw exception can carry provider payloads, model
        # names or key/project hints, so it goes to the server log only.
        logger.exception("Agent run failed")
        if is_quota_error(exc):
            raise HTTPException(
                status_code=503,
                detail="The model quota is exhausted. Please try again shortly.",
                headers={"Retry-After": str(QUOTA_RETRY_AFTER_SECONDS)},
            ) from None
        raise HTTPException(
            status_code=502, detail="The upstream model request failed."
        ) from None
