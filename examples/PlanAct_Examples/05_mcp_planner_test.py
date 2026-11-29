"""05_mcp_planner_test.py

PlanActAgent planning against a local MCP server.

Expected local MCP server location (URL):
  http://localhost:8000/mcp

Updated to use PlanActAgent (formerly PlannerAgent).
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
planner.register_tools(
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
