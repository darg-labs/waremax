"""Typed OpenEnv client for the WareMax operator server.

    from waremax_openenv import WarehouseOpsClient

    with WarehouseOpsClient(base_url="http://127.0.0.1:8000").sync() as env:
        env.reset(seed=0, scenario="StandardTight")
        print(env.call_tool("get_state"))
        env.call_tool("finish")
        print(env.state().result["reward"])
"""

from __future__ import annotations

from typing import Any, Dict

from openenv.core.mcp_client import MCPToolClient

from waremax_openenv.environment import WarehouseOpsState


class WarehouseOpsClient(MCPToolClient):
    """``MCPToolClient`` whose ``state()`` returns the full :class:`WarehouseOpsState`."""

    def _parse_state(self, payload: Dict[str, Any]) -> WarehouseOpsState:
        return WarehouseOpsState(**payload)
