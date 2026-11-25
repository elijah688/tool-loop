"""Where the model lives. Override any of these with env vars."""

import os

PROJECT = os.environ.get("GOOGLE_CLOUD_PROJECT", "donnafit-dev")
LOCATION = os.environ.get("GOOGLE_CLOUD_LOCATION", "global")  # 3.5-flash: global only
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
THINKING_LEVEL = os.environ.get("GEMINI_THINKING", "minimal")  # minimal | low | medium | high
MAX_TURNS = int(os.environ.get("AGENT_MAX_TURNS", "5"))  # model calls per prompt before giving up
TOOL_TIMEOUT = float(os.environ.get("AGENT_TOOL_TIMEOUT", "10"))  # seconds per tool call
