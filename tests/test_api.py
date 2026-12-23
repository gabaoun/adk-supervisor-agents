import asyncio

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
    assert body["message"] == "ADK Supervisor Agents API is running"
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


def _ok_agent(monkeypatch):
    async def fake_run_agent_async(config, message):
        return "ok"

    monkeypatch.setattr(api_module, "run_agent_async", fake_run_agent_async)


def test_spoofed_forwarded_for_cannot_dodge_the_limit_behind_a_proxy(monkeypatch):
    monkeypatch.setattr(api_module, "RATE_LIMIT_PER_HOUR", 1)
    monkeypatch.setattr(api_module, "TRUSTED_PROXY_HOPS", 1)
    _ok_agent(monkeypatch)

    # The proxy appends the real peer (203.0.113.7); the client rotates the
    # first entry on every request.
    first = client.post(
        "/chat", json={"message": "hi"}, headers={"X-Forwarded-For": "1.1.1.1, 203.0.113.7"}
    )
    second = client.post(
        "/chat", json={"message": "hi"}, headers={"X-Forwarded-For": "2.2.2.2, 203.0.113.7"}
    )

    assert first.status_code == 200
    assert second.status_code == 429


def test_distinct_clients_behind_the_proxy_get_separate_buckets(monkeypatch):
    monkeypatch.setattr(api_module, "RATE_LIMIT_PER_HOUR", 1)
    monkeypatch.setattr(api_module, "TRUSTED_PROXY_HOPS", 1)
    _ok_agent(monkeypatch)

    for ip in ("203.0.113.7", "198.51.100.9"):
        response = client.post("/chat", json={"message": "hi"}, headers={"X-Forwarded-For": ip})
        assert response.status_code == 200


def test_forwarded_for_is_ignored_without_a_trusted_proxy(monkeypatch):
    monkeypatch.setattr(api_module, "RATE_LIMIT_PER_HOUR", 1)
    monkeypatch.setattr(api_module, "TRUSTED_PROXY_HOPS", 0)
    _ok_agent(monkeypatch)

    assert client.post(
        "/chat", json={"message": "hi"}, headers={"X-Forwarded-For": "1.1.1.1"}
    ).status_code == 200
    assert client.post(
        "/chat", json={"message": "hi"}, headers={"X-Forwarded-For": "2.2.2.2"}
    ).status_code == 429


def test_idle_clients_are_evicted_from_the_log():
    api_module._check_rate_limit("old-client", now=1000.0)
    later = 1000.0 + api_module._RATE_LIMIT_WINDOW_SECONDS + 1

    api_module._check_rate_limit("new-client", now=later)

    assert "old-client" not in api_module._request_log
    assert "new-client" in api_module._request_log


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


def test_chat_gives_up_with_504_when_the_model_is_too_slow(monkeypatch):
    async def slow_run_agent_async(config, message):
        await asyncio.sleep(5)
        return "too late"

    monkeypatch.setattr(api_module, "run_agent_async", slow_run_agent_async)
    monkeypatch.setattr(api_module, "CHAT_TIMEOUT_SECONDS", 0.05)

    response = client.post("/chat", json={"message": "hi"})

    assert response.status_code == 504
    assert "taking too long" in response.json()["detail"]
