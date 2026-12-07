"""Name doors of ParamSpec and AtomicInvokable (pass P3, steps 3)."""
from __future__ import annotations

import unicodedata

import pytest

from atomic_agentic.adapters.toolification import to_tool
from atomic_agentic.invokables.atomic_invokable import AtomicInvokable
from atomic_agentic.models.agents.sandbox import STATEMENT_STRICT
from atomic_agentic.models.parameters import ParamSpec
from atomic_agentic.tools import Tool
from atomic_agentic.utils.statements import compile_statements, run_statement

from ..agents.conftest import add, make_stub_tool_agent

COMP = "కై"
DEC = "కై"


@pytest.fixture(autouse=True)
def _pair_is_one_identifier():
    assert unicodedata.normalize("NFKC", DEC) == COMP
    assert DEC != COMP


def _spec(name):
    return ParamSpec(name=name, index=0, kind=ParamSpec.POSITIONAL_OR_KEYWORD, type="Any")


class _Inv(AtomicInvokable):
    def __init__(self, name=COMP, parameters=None):
        super().__init__(
            name=name,
            description=".",
            parameters=[_spec("a")] if parameters is None else parameters,
            return_type="Any",
        )

    def _invoke_impl(self, inputs):
        return {"result": 1}

    async def _async_invoke_impl(self, inputs):
        return self._invoke_impl(inputs)


class TestParamSpecDoor:
    def test_decomposed_name_is_stored_composed(self):
        assert _spec(DEC).name == COMP

    def test_telugu_name_is_accepted(self):
        assert _spec("పేరు").name == "పేరు"

    def test_keyword_raises(self):
        with pytest.raises(ValueError, match="keyword"):
            _spec("class")

    def test_padded_name_raises(self):
        with pytest.raises(ValueError):
            _spec(" a")

    def test_non_str_raises_type_error(self):
        with pytest.raises(TypeError):
            _spec(3)


class TestAtomicInvokableDoor:
    def test_decomposed_name_is_stored_composed(self):
        inv = _Inv(name=DEC)
        assert inv.name == COMP
        assert inv.__name__ == COMP

    def test_keyword_name_raises(self):
        with pytest.raises(ValueError, match="keyword"):
            _Inv(name="class")

    def test_two_spellings_of_one_parameter_are_duplicates(self):
        params = [_spec(COMP), ParamSpec(name=DEC, index=1, kind=ParamSpec.POSITIONAL_OR_KEYWORD, type="Any")]
        with pytest.raises(TypeError, match="duplicate"):
            _Inv(parameters=params)

    def test_to_tool_registers_under_the_composed_name(self):
        assert to_tool(add, name=DEC).name == COMP


class TestTelugu:
    def test_telugu_tool_and_parameter_are_callable_from_a_script_in_either_spelling(self):
        tool = Tool(function=lambda x, y: x + y, name=DEC, description="Adds.")
        agent = make_stub_tool_agent(tools=[tool])
        assert COMP in agent.toolbox
        for spelling in (COMP, DEC):
            statement = compile_statements(f"r = {spelling}(1, 2)", STATEMENT_STRICT, limit=1)[0][0]
            assert run_statement(statement, {}, agent.toolbox.dispatch_tools) is not None

    def test_telugu_parameter_name_on_a_callable_tool(self):
        ns = {}
        exec("def greet(పేరు: str) -> str:\n    return పేరు", ns)
        tool = Tool(function=ns["greet"], description="Greets.")
        assert [p.name for p in tool.parameters] == ["పేరు"]
        assert tool.invoke({"పేరు": "hi"}).result == "hi"
