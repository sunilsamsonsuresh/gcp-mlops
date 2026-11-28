"""A small local model registry, stored in models/registry.json.

The registry records each model version, its key metrics, and its status:
  live        the version that serves predictions (only one at a time)
  challenger  a trained version that is not live

Promotion (challenger to live) comes in Phase 5, with the v1 vs v2 gate.
"""

import json

from app.config import MODELS_DIR

REGISTRY_PATH = MODELS_DIR / "registry.json"


def load_registry():
    if not REGISTRY_PATH.exists():
        return {"models": {}}
    return json.loads(REGISTRY_PATH.read_text())


def save_registry(registry):
    REGISTRY_PATH.write_text(json.dumps(registry, indent=2) + "\n")


def live_version():
    """Return the name of the live version, or None if there is none."""
    for version, entry in load_registry()["models"].items():
        if entry["status"] == "live":
            return version
    return None


def register_model(version, details, status):
    """Add or update one version in the registry.

    Only one version can be live. To replace a live version, use the promotion
    step (Phase 5), not this function.
    """
    if status not in ("live", "challenger"):
        raise ValueError(f"Unknown status: {status}")
    current_live = live_version()
    if status == "live" and current_live not in (None, version):
        raise ValueError(f"{current_live} is already live. Register {version} as challenger.")

    registry = load_registry()
    registry["models"][version] = {**details, "status": status}
    save_registry(registry)
