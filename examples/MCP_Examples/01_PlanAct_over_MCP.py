"""01_PlanAct_over_MCP.py

PlanActAgent planning against a local MCP server: every tool the server
exposes becomes a tool of the agent.

Start the server first (``python sample_mcp_server.py`` in this folder), which
serves http://localhost:8000/mcp. ``test_stdio.py``, ``test_sse.py`` and
``test_http.py`` check each transport on its own.
"""
from atomic_agentic.agents import PlanActAgent
from atomic_agentic.mcp import MCPClientHub

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from shared_engine import llm_engine

planner = PlanActAgent(
    name="MCP_Agent",
    description="Creates plans utilizing our sample MCP server",
    llm_engine=llm_engine,
    replanning_limit=2,
)

# Register all tools from MCP server (bulk discover via a hub entry in the list).
planner.sandbox.register_tools(
    [MCPClientHub("http://localhost:8000/mcp", "streamable_http")]
)

result = planner.invoke(
    {
        "prompt": (
            "Give me the derivative of the function: 'x**5 + 1' at the point x = 2. "
            "Then, multiply by 10, and return the output."
        )
    }
)

print(result.result, type(result.result))
