"""Export surface of ``atomic_agentic.agents``: the tool-agent families."""

import atomic_agentic.agents as agents
from atomic_agentic.agents.codeact import CodeActAgent as ModuleCodeActAgent
from atomic_agentic.agents.sandbox import Sandbox as ModuleSandbox
from atomic_agentic.agents import PlanActAgent, ReActAgent, ToolStatementAgent
from atomic_agentic.agents.toolagent import ToolAgent
from atomic_agentic.agents.toolstatementagent import (
    ToolStatementAgent as ModuleToolStatementAgent,
)


def test_every_all_name_resolves():
    for name in agents.__all__:
        assert hasattr(agents, name)


def test_tool_statement_agent_is_exported():
    assert "ToolStatementAgent" in agents.__all__
    assert ToolStatementAgent is ModuleToolStatementAgent


def test_statement_family_hierarchy():
    assert issubclass(ToolStatementAgent, ToolAgent)
    assert issubclass(PlanActAgent, ToolStatementAgent)
    assert issubclass(ReActAgent, ToolStatementAgent)


def test_code_act_agent_is_exported_beside_the_statement_family():
    assert "CodeActAgent" in agents.__all__
    assert "Sandbox" in agents.__all__
    assert agents.Sandbox is ModuleSandbox
    assert agents.CodeActAgent is ModuleCodeActAgent
    assert issubclass(agents.CodeActAgent, ToolAgent)
    assert not issubclass(agents.CodeActAgent, ToolStatementAgent)
