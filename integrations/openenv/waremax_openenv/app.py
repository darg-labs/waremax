"""FastAPI app serving :class:`WarehouseOpsEnvironment` over HTTP/WebSocket and MCP.

    uvicorn waremax_openenv.app:app --host 127.0.0.1 --port 8000
    # or: python -m waremax_openenv.app

Environment variables: ``WAREMAX_SCENARIO`` (default ``StandardTight``),
``WAREMAX_MAX_TOOL_CALLS`` (default 200), ``MAX_CONCURRENT_ENVS`` (default 8).
The server has no authentication; bind it to localhost or a private network.
"""

from __future__ import annotations

import os
from functools import partial

from openenv.core.env_server.http_server import create_app
from openenv.core.env_server.mcp_types import CallToolAction, CallToolObservation
from openenv.core.env_server.types import Observation

from waremax_openenv.environment import WarehouseOpsEnvironment, WarehouseOpsState


def build_app(scenario: str | None = None, max_tool_calls: int | None = None, max_concurrent_envs: int | None = None):
    factory = partial(
        WarehouseOpsEnvironment,
        scenario=scenario or os.getenv("WAREMAX_SCENARIO", "StandardTight"),
        max_tool_calls=max_tool_calls or int(os.getenv("WAREMAX_MAX_TOOL_CALLS", "200")),
    )
    return create_app(
        factory,
        CallToolAction,
        CallToolObservation,
        env_name="waremax_ops",
        max_concurrent_envs=max_concurrent_envs or int(os.getenv("MAX_CONCURRENT_ENVS", "8")),
        state_cls=WarehouseOpsState,
        reset_observation_cls=Observation,
    )


app = build_app()


def main() -> None:
    import uvicorn

    uvicorn.run(app, host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8000")))


if __name__ == "__main__":
    main()
