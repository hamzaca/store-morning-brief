"""Expose the retail tools as an MCP server (stdio), so any MCP client
(Claude Desktop, ADK agents, Gemini Enterprise connectors, ...) can use them.

    pip install "mcp>=1.2"
    storebrief mcp            # or: python -m storebrief.tools.mcp_server

Works with the MCP Python SDK 1.x (FastMCP) and 2.x (MCPServer).
"""
from __future__ import annotations

import functools
import inspect

from ..config import DEFAULT_DB
from .retail import TOOL_SPECS, RetailDB, RetailTools


def build_server(db_path=DEFAULT_DB):
    try:  # MCP SDK 2.x
        from mcp.server.mcpserver import MCPServer as Server
    except ImportError:  # MCP SDK 1.x
        from mcp.server.fastmcp import FastMCP as Server

    tools = RetailTools(RetailDB(db_path))
    server = Server("storebrief-retail")
    for name, spec in TOOL_SPECS.items():
        fn = getattr(tools, name)

        @functools.wraps(fn)
        def wrapper(*a, _fn=fn, **kw):
            return _fn(*a, **kw)

        wrapper.__signature__ = inspect.signature(fn)
        server.add_tool(wrapper, name=name, description=spec["description"])
    return server


def main(db_path=DEFAULT_DB) -> None:
    build_server(db_path).run("stdio")


if __name__ == "__main__":
    main()
