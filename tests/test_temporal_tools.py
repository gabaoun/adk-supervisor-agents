from datetime import UTC, datetime

from src.cabamodel.application import temporal_agent


class _FrozenClock(datetime):
    @classmethod
    def now(cls, tz=None):
        return datetime(2026, 3, 2, 1, 30, 0, tzinfo=UTC).astimezone(tz)


def test_time_is_given_in_brasilia_and_says_so(monkeypatch):
    monkeypatch.setattr(temporal_agent, "datetime", _FrozenClock)

    assert temporal_agent.get_current_time() == "22:30:00 (Brasília time, UTC-3)"


def test_weekday_follows_the_brasilia_date(monkeypatch):
    monkeypatch.setattr(temporal_agent, "datetime", _FrozenClock)

    # 01:30 UTC on Monday is still Sunday evening in Brasília.
    assert temporal_agent.get_current_weekday() == "Sunday"
