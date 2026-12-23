<div align="center">
  <img src="docs/hero.png" alt="adk-supervisor-agents hero image" width="100%">
</div>

# adk-supervisor-agents: Gemini Supervisor Agent on Google ADK

<p align="center">
  <img src="https://github.com/gabaoun/adk-supervisor-agents/actions/workflows/ci.yml/badge.svg" />
  <img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Python-3.14+-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Powered_by-Gemini-blue?style=for-the-badge&logo=google-gemini" />
</p>

A small, tested demo of multi-agent orchestration with the **Google Agent Development Kit (ADK)**
behind a **FastAPI** endpoint. A Gemini **supervisor agent** decides, through native function
calling, whether to delegate a request to one of two sub-agents (a time/date agent with clock
tools, and a general support agent), then writes the final answer from their replies.

It is a compact portfolio project, not a general-purpose framework: three agents, one endpoint,
in-memory sessions, single process.

**Live Demo:** [adk-supervisor-agents.onrender.com/ui](https://adk-supervisor-agents.onrender.com/ui) (Render free tier,
cold starts can take ~1 min; 5 requests/hour per client). Swagger at
[/docs](https://adk-supervisor-agents.onrender.com/docs).

---

## What it actually does

- **Supervisor delegation (agent-as-tool).** `Supervisor_Agent` gets two async tools,
  `ask_temporal_agent` and `ask_c4b4_agent`. When the model calls one, the tool runs a complete,
  separate sub-agent through the same ADK `Runner` and returns its text to the supervisor. The
  model chooses whether and which tool to call; the code does not route by keywords. A test
  (`tests/test_supervisor_delegation.py`) drives the real ADK Runner with fake LLMs to prove the
  function-call -> sub-agent -> answer round trip.
- **Retry on transient errors only.** `tenacity`, 3 attempts, exponential backoff (4-10 s), applied
  per agent run. Retries on HTTP 429/500/502/503/504 from the Gemini API (read from the
  `google-genai` error's status code, not by matching message text), `TimeoutError` and
  `ConnectionError`. 400/401/403 and our own bugs fail fast.
- **Model fallback.** If the primary model returns 404 or still returns 5xx after the retries, the
  run is attempted once on `gemini-flash-lite-latest`. Quota errors (429) do not fall back, and a spent daily quota is not retried.
- **Graceful sub-agent failure.** If a sub-agent fails, its tool returns a short "unavailable"
  message to the supervisor instead of failing the whole turn.
- **Proper HTTP errors.** Failures are re-raised, never returned as a 200 with error text. `/chat`
  maps quota exhaustion to `503` + `Retry-After` and other upstream failures to `502`, with a
  generic message; the raw exception only goes to the server log.
- **Per-client rate limit.** In-memory sliding window on `/chat` (default 5 requests/hour/client).
  Behind a proxy the client is taken from `X-Forwarded-For`, counting `TRUSTED_PROXY_HOPS` entries
  from the right, so a caller cannot dodge the limit by sending a fake first entry. Single process,
  resets on restart; fine for a demo, not for multi-instance production.
- **Input bounds.** `message` must be 1-2000 characters (422 otherwise).
- **Validated agent definitions.** Agents are Pydantic v2 `AgentConfig` objects, validated at
  import time.

### Known limits

- Each agent run uses a fresh `InMemorySessionService`: no conversation memory between requests.
- Retries wrap a whole agent run, so a retry can repeat tool calls already made in that run.
- Adding a sub-agent means defining an `AgentConfig` **and** a delegation tool on the supervisor.
- `agent_type` in the request body is accepted for backward compatibility and ignored.
- The correct `TRUSTED_PROXY_HOPS` for Render is set to 1 in `render.yaml`; it has not been
  confirmed against the live proxy chain.

---

## Quickstart

```bash
git clone https://github.com/gabaoun/adk-supervisor-agents.git
cd adk-supervisor-agents
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -e ".[test]"

cp .env.example .env        # then set GOOGLE_API_KEY
python main.py              # http://127.0.0.1:8000/ui and /docs
```

Run the checks used in CI:

```bash
python -m pytest -q
pip install ruff mypy && ruff check . && mypy src/
```

The test suite needs no API key or network: the model calls are faked.

### Programmatic usage

```python
import asyncio

from src.cabamodel.application.supervisor_agent import supervisor_config
from src.cabamodel.infrastructure.agent_service import run_agent_async

print(asyncio.run(run_agent_async(supervisor_config, "What day is it today?")))
```

`run_agent_async` returns the agent's text or raises the upstream error after retry/fallback.

---

## Architecture

Code is split into `domain` (the `AgentConfig` schema), `application` (agent definitions and the
supervisor's delegation tools) and `infrastructure` (ADK runner, retry/fallback, HTTP layer). The
layering is loose: the supervisor's tools call the infrastructure runner directly.

```mermaid
flowchart TD
    A["POST /chat {message}"] --> RL{"rate limit<br/>(per client)"}
    RL -->|over limit| R429["429"]
    RL --> S["run_agent_async(Supervisor_Agent)"]
    S --> R["ADK Runner: Gemini function-calling loop<br/>(retry on 429/5xx/timeouts, fallback on 404/5xx)"]
    R -->|tool call| T1["ask_temporal_agent -> Temporal_Tool_Agent<br/>(get_current_time, get_current_weekday)"]
    R -->|tool call| T2["ask_c4b4_agent -> C4B4_Assistant"]
    T1 --> R
    T2 --> R
    R --> OK["200 {response, agent_name}"]
    R -->|quota exhausted| E503["503 + Retry-After"]
    R -->|other upstream failure| E502["502"]
```

```text
adk-supervisor-agents/
├── main.py                              # local entry point (env check + uvicorn)
├── render.yaml                          # Render blueprint
├── src/cabamodel/
│   ├── domain/models.py                 # AgentConfig (Pydantic v2)
│   ├── application/
│   │   ├── supervisor_agent.py          # supervisor + async delegation tools
│   │   ├── temporal_agent.py            # time/date agent with clock tools
│   │   └── c4b4_bot.py                  # support agent (no tools)
│   └── infrastructure/
│       ├── agent_service.py             # AgentFactory, Runner, retry, fallback
│       ├── api.py                       # FastAPI app, rate limit, error mapping
│       └── static/index.html            # chat UI served at /ui
└── tests/
```

## Agents

| Agent                 | Model                 | Tools                                        |
| :-------------------- | :-------------------- | :------------------------------------------- |
| `Supervisor_Agent`    | `gemini-3.5-flash-lite` | `ask_temporal_agent`, `ask_c4b4_agent`       |
| `Temporal_Tool_Agent` | `gemini-3.5-flash-lite` | `get_current_time`, `get_current_weekday`    |
| `C4B4_Assistant`      | `gemini-3.5-flash-lite` | none                                         |

Fallback model for all agents: `gemini-flash-lite-latest`.

---

## API

### `POST /chat`

```json
{ "message": "What time is it now?" }
```

```json
{ "response": "It is currently 14:32:05 (Brasília time, UTC-3).", "agent_name": "Supervisor_Agent" }
```

| Status | When |
| :----- | :--- |
| `200`  | Agent answered |
| `422`  | `message` missing, empty or over 2000 characters |
| `429`  | Per-client rate limit hit |
| `502`  | Upstream model failure after retries/fallback |
| `503`  | Gemini quota exhausted (`Retry-After` header set) |

### `GET /`

Status probe. `GET /ui` serves the chat page, `GET /docs` the OpenAPI UI.

## Configuration

| Variable                   | Default      | Description |
| :------------------------- | :----------- | :---------- |
| `GOOGLE_API_KEY`           | *(required)* | Gemini API key. `main.py` refuses to start without it; under plain `uvicorn` a missing key surfaces as `502` on `/chat`. |
| `CHAT_RATE_LIMIT_PER_HOUR` | `5`          | Requests per client per hour on `/chat`. |
| `TRUSTED_PROXY_HOPS`       | `0`          | Reverse proxies that append to `X-Forwarded-For`. `0` ignores the header (direct connections); `render.yaml` sets `1`. |

## Tech stack

Python 3.14+, google-adk, google-genai, FastAPI + uvicorn, Pydantic v2, tenacity, python-dotenv;
pytest, ruff, mypy (strict) in CI.

## License

Apache 2.0. See `LICENSE`.
