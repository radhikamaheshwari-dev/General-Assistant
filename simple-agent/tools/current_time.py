"""The model cannot know today's date; this tells it."""
from datetime import datetime
from zoneinfo import ZoneInfo

from langchain_core.tools import tool


@tool
def current_time(timezone: str = "UTC") -> str:
    """Current date and time in an IANA time zone such as 'Asia/Kolkata' or 'America/New_York'. Default is UTC."""
    return datetime.now(ZoneInfo(timezone)).strftime("%A, %d %B %Y, %H:%M:%S %Z")
