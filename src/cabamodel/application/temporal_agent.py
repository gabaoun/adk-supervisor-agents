from datetime import datetime, timedelta, timezone

from src.cabamodel.domain.models import AgentConfig

# Brazil has had no daylight saving time since 2019, so a fixed offset is enough
# and needs no timezone database on the server.
BRASILIA = timezone(timedelta(hours=-3))


def get_current_time() -> str:
    """Retrieves the current time in Brasília (UTC-3).

    Returns:
        str: Time as HH:MM:SS followed by the timezone it refers to.
    """
    return datetime.now(BRASILIA).strftime("%H:%M:%S (Brasília time, UTC-3)")

def get_current_weekday() -> str:
    """Retrieves the current day of the week.

    Returns:
        str: Current weekday in Brasília (e.g., 'Monday').
    """
    return datetime.now(BRASILIA).strftime("%A")

# Temporal agent configuration with strict validation
temporal_config = AgentConfig(
    name="Temporal_Tool_Agent",
    model="gemini-3.5-flash-lite",
    description="A specialized temporal agent capable of retrieving real-time system clock data.",
    instruction="""You are the Temporal Tool Agent, a precise assistant focused on providing 
    accurate time and date information. Use the provided system tools to answer temporal 
    queries accurately and professionally. Always tell the user the timezone
    returned by the tool.""",
    tools=[get_current_time, get_current_weekday]
)


