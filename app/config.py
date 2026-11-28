"""Project settings, read from environment variables.

Secrets and project IDs come from the .env file (see .env.example).
They are never written in code.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Project root folder (one level above this "app" folder).
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load .env if it exists. Real environment variables win over .env values.
load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

GCP_PROJECT_ID = os.getenv("GCP_PROJECT_ID", "")
GCP_REGION = os.getenv("GCP_REGION", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "")


def require(name: str) -> str:
    """Return the value of an environment variable, or stop with a clear error.

    Use this only where a value is truly needed, for example the GCP project ID
    before a BigQuery call. It does not print the value, so secrets stay hidden.
    """
    value = os.getenv(name, "")
    if not value:
        raise RuntimeError(f"Missing setting {name}. Add it to your .env file.")
    return value
