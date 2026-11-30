import pytest
from fastapi.testclient import TestClient
from google.genai import errors

import src.cabamodel.infrastructure.api as api_module
from src.cabamodel.infrastructure.api import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def _reset_rate_limit():
    api_module._request_log.clear()
    yield
    api_module._request_log.clear()


def test_ui_serves_the_chat_page():
    response = client.get("/ui")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "/chat" in response.text


def test_root_reports_service_is_running():
    response = client.get("/")

    assert response.status_code == 200
    body = response.json()
    assert body["message"] == "CabaModel API is running (Level 2)"
    assert body["docs"] == "/docs"


def test_chat_routes_to_the_supervisor_agent(monkeypatch):
    async def fake_run_agent_async(config, message):
        assert message == "what time is it?"
        return f"mocked response from {config.name}"

    # The model call itself is mocked - this test exercises routing/response
    # shaping, not the real Gemini API (no key or network access in CI).
    monkeypatch.setattr(api_module, "run_agent_async", fake_run_agent_async)

    response = client.post("/chat", json={"message": "what time is it?"})

    assert response.status_code == 200
    body = response.json()
    assert body["response"] == "mocked response from Supervisor_Agent"
    assert body["agent_name"] == "Supervisor_Agent"


def _failing_with(exc):
    async def failing_run_agent_async(config, message):
        raise exc

    return failing_run_agent_async


def test_chat_maps_upstream_failure_to_502_without_leaking_details(monkeypatch):
    secret = "project=my-gcp-project key=AIza-not-for-users"
    monkeypatch.setattr(api_module, "run_agent_async", _failing_with(RuntimeError(secret)))

    response = client.post("/chat", json={"message": "hi"})

    assert response.status_code == 502
    assert response.json()["detail"] == "The upstream model request failed."
    assert secret not in response.text


def test_chat_maps_quota_exhaustion_to_503_with_retry_after(monkeypatch):
    quota = errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}})
    monkeypatch.setattr(api_module, "run_agent_async", _failing_with(quota))

    response = client.post("/chat", json={"message": "hi"})

    assert response.status_code == 503
    assert response.headers["retry-after"] == str(api_module.QUOTA_RETRY_AFTER_SECONDS)
    assert "RESOURCE_EXHAUSTED" not in response.text


def test_chat_allows_requests_up_to_the_configured_limit(monkeypatch):
    monkeypatch.setattr(api_module, "RATE_LIMIT_PER_HOUR", 3)

    async def fake_run_agent_async(agent, message):
        return "ok"

    monkeypatch.setattr(api_module, "run_agent_async", fake_run_agent_async)

    for _ in range(3):
        response = client.post("/chat", json={"message": "hi"})
        assert response.status_code == 200


def test_chat_blocks_requests_beyond_the_configured_limit(monkeypatch):
    monkeypatch.setattr(api_module, "RATE_LIMIT_PER_HOUR", 2)

    async def fake_run_agent_async(agent, message):
        return "ok"

    monkeypatch.setattr(api_module, "run_agent_async", fake_run_agent_async)

    for _ in range(2):
        assert client.post("/chat", json={"message": "hi"}).status_code == 200

    response = client.post("/chat", json={"message": "hi"})

    assert response.status_code == 429
    assert "Rate limit exceeded" in response.json()["detail"]


def test_chat_rate_limit_resets_after_the_window_elapses(monkeypatch):
    monkeypatch.setattr(api_module, "RATE_LIMIT_PER_HOUR", 1)

    async def fake_run_agent_async(agent, message):
        return "ok"

    monkeypatch.setattr(api_module, "run_agent_async", fake_run_agent_async)

    assert client.post("/chat", json={"message": "hi"}).status_code == 200
    assert client.post("/chat", json={"message": "hi"}).status_code == 429

    # Simulate the window elapsing by rewriting the logged timestamp directly.
    for client_id in api_module._request_log:
        api_module._request_log[client_id] = [
            t - api_module._RATE_LIMIT_WINDOW_SECONDS - 1 for t in api_module._request_log[client_id]
        ]

    assert client.post("/chat", json={"message": "hi"}).status_code == 200
