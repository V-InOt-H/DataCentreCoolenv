"""
Server module for Enhanced DataCenterCoolEnv.

FastAPI server that exposes the Enhanced DataCenterCool environment via OpenEnv API.
"""

from __future__ import annotations

from typing import Any, Optional

from openenv.core.env_server import (
    Action,
    Observation,
    State,
    create_fastapi_app,
)

from env import EnhancedDataCenterCoolEnv, CoolingAction, CoolObservation, CoolState


def create_env() -> EnhancedDataCenterCoolEnv:
    """Environment factory for OpenEnv."""
    return EnhancedDataCenterCoolEnv()


app = create_fastapi_app(
    create_env,
    CoolingAction,
    CoolObservation,
)


def main():
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)


if __name__ == "__main__":
    main()
