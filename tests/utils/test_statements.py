"""The statement core: compile, check, run, call counts, batches, renderers.

Uses a scripted tool set (plain ``Tool``s over small functions); no model calls.
"""

from __future__ import annotations

import asyncio
import ast

import pytest

from atomic_agentic.agents.sandbox import Sandbox
from atomic_agentic.constants.agents import ATTR_ALIAS, PY_BUILTIN_ALIAS
from atomic_agentic.constants.core import NO_VAL
from atomic_agentic.exceptions import BlackboardParseError
from atomic_agentic.agents.sandbox import Sandbox
from atomic_agentic.models.agents.statement_models import Statement, Step
from atomic_agentic.tools import Tool
from atomic_agentic.utils.statements import (
    async_run_statement,
    calls_used,
    check_statements,
    compile_statements,
    plan_batches,
    planned_calls,
    render_statement_failure,
    render_statements,
    run_statement,
)

CALLS: list[str] = []


def add(a: int, b: int) -> int:
    return a + b


def mul(a: int, b: int) -> int:
    return a * b


def boom(x: int) -> int:
    raise ValueError("bad")


def log(text: str) -> None:
    CALLS.append(text)


def make_list(x: int) -> list:
    return [x]


TOOLBOX = {
    name: Tool(function=fn, name=name, description=name)
    for name, fn in [("add", add), ("mul", mul), ("boom", boom), ("log", log), ("make_list", make_list)]
}


BOX = Sandbox(list(TOOLBOX.values()))

TOOLS = {**TOOLBOX, **{k: v for k, v in Sandbox().dispatch_tools.items() if k in (PY_BUILTIN_ALIAS, ATTR_ALIAS)}}


def one(text: str):
    statements, _ = compile_statements(text, Sandbox(), limit=1)
    return statements[0]


def plan(text: str):
    statements, _ = compile_statements(text, Sandbox(), limit=None)
    return statements


# ----------------------------------------------------------------------- #
# compile
# ----------------------------------------------------------------------- #
def test_composed_statement_has_hoisted_steps_then_its_own():
    st = one("x = add(mul(2, 3), 4)")
    assert st.target == "x"
    assert [s.text for s in st.steps] == ["mul(2, 3)", "add(_SUB_0, 4)"]
    assert st.steps[0].name == "_SUB_0" and st.steps[1].name is None
    assert all(s.kind == "tool" and s.status == "not_run" for s in st.steps)


def test_call_free_assignment_is_one_eval_step():
    st = one("y = a + 1")
    assert [s.kind for s in st.steps] == ["eval"]
    assert st.target == "y"
    assert st.steps[0].tool is None and st.steps[0].text == "a + 1"


def test_builtin_and_method_steps_render_as_written():
    assert one("n = len(s)").steps[-1].text == "len(s)"
    assert one("u = s.upper()").steps[-1].text == "s.upper()"


def test_targets():
    assert one("log('hi')").target is None
    r = one("__result__ = 5")
    assert r.target == "__result__" and r.steps[0].kind == "eval"


def test_builtin_and_method_calls_are_tool_steps():
    assert one("n = len(s)").steps[-1].tool == PY_BUILTIN_ALIAS
    assert one("u = s.upper()").steps[-1].tool == ATTR_ALIAS


def test_limit_one_keeps_the_first_statement_and_counts_dropped():
    statements, dropped = compile_statements("a = add(1, 2)\nb = add(3, 4)\n__result__ = b", Sandbox(), limit=1)
    assert len(statements) == 1 and statements[0].source == "a = add(1, 2)"
    assert dropped == 2


def test_plan_mode_keeps_every_statement_with_its_source_and_ordinal():
    statements, dropped = compile_statements("a = add(1, 2)\nb = add(a, 4)\n__result__ = b", Sandbox(), limit=None, start_ordinal=5)
    assert dropped == 0
    assert [s.ordinal for s in statements] == [5, 6, 7]
    assert [s.source for s in statements] == ["a = add(1, 2)", "b = add(a, 4)", "__result__ = b"]


@pytest.mark.parametrize("limit", [1, None])
def test_the_sandbox_reaches_the_parser(limit):
    narrowed = Sandbox(builtin_level="none")
    statements, _ = compile_statements("n = len(s)", narrowed, limit=limit)
    assert statements[0].steps[-1].tool == "len"


def test_parse_errors_raise():
    with pytest.raises(BlackboardParseError):
        compile_statements("for x in y: pass", Sandbox(), limit=1)
    with pytest.raises(BlackboardParseError):
        compile_statements("x = a.nope", Sandbox(), limit=1)


def test_bad_limit_raises():
    with pytest.raises(ValueError):
        compile_statements("x = 1", Sandbox(), limit=2)


# ----------------------------------------------------------------------- #
# check
# ----------------------------------------------------------------------- #
def check(text: str, context=(), readonly=(), budget=None):
    return check_statements(
        plan(text), BOX, frozenset(context), frozenset(readonly), budget,
    )


def test_check_clean_and_unknown_tool_and_undefined_name():
    assert check("x = add(1, 2)\n__result__ = x") == []
    assert check("x = nope(1)")
    assert check("x = add(y, 2)")


def test_check_readonly_target_binding_and_budget():
    assert check("PI = add(1, 2)", context={"PI"}, readonly={"PI"})
    assert check("x = add(1, 2, 3)")
    over = check("a = add(1, 2)\nb = add(a, 3)", budget=1)
    assert len(over) == 1 and "makes 2 tool call(s)" in over[0]
    assert check("a = add(1, 2)\nb = add(a, 3)", budget=2) == []
    assert check("a = add(1, 2)\n__result__ = a", budget=1) == []


# ----------------------------------------------------------------------- #
# run
# ----------------------------------------------------------------------- #
def test_composed_statement_runs_innermost_first_and_binds_scratch():
    out = run_statement(one("x = add(mul(2, 3), 4)"), {}, TOOLS)
    assert out.status == "done" and out.value == 10
    assert [s.status for s in out.steps] == ["ran", "ran"]
    assert out.steps[0].value == 6 and out.steps[1].value == 10


def test_arithmetic_around_a_call_is_evaluated_in_the_consuming_step():
    out = run_statement(one("x = add(1 + mul(2, 3), 0)"), {}, TOOLS)
    assert out.value == 7
    assert len(out.steps) == 2


def test_names_come_from_the_namespace_and_it_is_not_mutated():
    ns = {"base": 5}
    out = run_statement(one("x = add(base, 1)"), ns, TOOLS)
    assert out.value == 6 and ns == {"base": 5}


def test_tool_step_keeps_full_result_and_value_is_the_same_object():
    out = run_statement(one("x = make_list(3)"), {}, TOOLS)
    step = out.steps[0]
    assert step.result is not None and step.result.invoker_id
    assert step.value is step.result.result


def test_eval_step_has_no_result():
    out = run_statement(one("y = base + 1"), {"base": 2}, TOOLS)
    assert out.value == 3 and out.steps[0].result is None and out.steps[0].value == 3


def test_bare_call_returning_none_is_done_with_value_none():
    out = run_statement(one("log('a')"), {}, TOOLS)
    assert out.status == "done" and out.value is None


def test_return_statement_value():
    out = run_statement(one("__result__ = base + 1"), {"base": 1}, TOOLS)
    assert out.status == "done" and out.value == 2


def test_builtin_and_method_calls_run():
    assert run_statement(one("n = len(s)"), {"s": "abcd"}, TOOLS).value == 4
    assert run_statement(one("u = s.upper()"), {"s": "ab"}, TOOLS).value == "AB"


def test_mid_statement_failure_keeps_what_ran_and_stops():
    out = run_statement(one("x = add(mul(2, 3), boom(1))"), {}, TOOLS)
    assert out.status == "failed" and out.value is NO_VAL
    statuses = [s.status for s in out.steps]
    assert statuses == ["ran", "failed", "not_run"]
    assert out.steps[0].value == 6 and out.steps[0].result is not None
    assert isinstance(out.steps[1].error, Exception)
    assert out.steps[2].error is None and out.steps[2].result is None


def test_resolution_failure_records_the_error():
    out = run_statement(one("x = add(missing, 1)"), {}, TOOLS)
    assert out.status == "failed"
    step = out.steps[0]
    assert step.status == "failed" and step.error is not None and step.result is None


def test_run_returns_a_new_statement_and_leaves_the_planned_one():
    planned = one("x = add(1, 2)")
    out = run_statement(planned, {}, TOOLS)
    assert out is not planned
    assert planned.status == "not_run" and planned.steps[0].status == "not_run"


def test_base_exception_propagates():
    def stop(x: int) -> int:
        raise KeyboardInterrupt

    tool = Tool(function=stop, name="stop", description="stop")
    with pytest.raises(KeyboardInterrupt):
        run_statement(one("y = stop(1)"), {}, {"stop": tool})


def test_async_run_matches_sync():
    st = one("x = add(mul(2, 3), 4)")
    sync_out = run_statement(st, {}, TOOLS)
    async_out = asyncio.run(async_run_statement(st, {}, TOOLS))
    assert async_out.value == sync_out.value == 10
    assert [s.status for s in async_out.steps] == [s.status for s in sync_out.steps]
    failed = asyncio.run(async_run_statement(one("x = add(boom(1), 2)"), {}, TOOLS))
    assert [s.status for s in failed.steps] == ["failed", "not_run"]


# ----------------------------------------------------------------------- #
# cost
# ----------------------------------------------------------------------- #
def test_planned_calls_counts_tool_steps_only():
    assert planned_calls(one("x = add(mul(2, 3), 4)")) == 2
    assert planned_calls(one("y = a + 1")) == 0
    assert planned_calls(one("__result__ = a + 1")) == 0
    assert planned_calls(one("__result__ = add(1, 2)")) == 1
    assert planned_calls(one("log('x')")) == 1


def test_calls_used_counts_ran_and_failed_calls_not_unrun():
    failed = run_statement(one("x = add(mul(2, 3), boom(1))"), {}, TOOLS)
    assert calls_used([failed]) == 2
    assert calls_used([one("x = add(1, 2)")]) == 0
    done = run_statement(one("y = a + 1"), {"a": 1}, TOOLS)
    assert calls_used([failed, done]) == 2
    assert calls_used([run_statement(one("__result__ = base + 1"), {"base": 1}, TOOLS)]) == 0


def test_check_statements_budget_counts_planned_calls():
    sts = plan("a = x + 1\nb = y + 1")
    names = frozenset({"x", "y"})
    # Plain assignments spend nothing.
    assert check_statements(sts, Sandbox(), names, frozenset(), 0) == []
    calls = plan("a = add(1, 2)\nb = add(a, 3)")
    over = check_statements(calls, BOX, frozenset(), frozenset(), 1)
    assert len(over) == 1 and "makes 2 tool call(s)" in over[0]
    assert check_statements(calls, BOX, frozenset(), frozenset(), None) == []


# ----------------------------------------------------------------------- #
# batches
# ----------------------------------------------------------------------- #
def ordinals(batches):
    return [[s.ordinal for s in w] for w in batches]


def test_independent_statements_share_a_batch_and_dependents_do_not():
    sts = plan("a = add(1, 2)\nb = add(3, 4)\nc = add(a, b)\n__result__ = c")
    assert ordinals(plan_batches(sts, None)) == [[0, 1], [2], [3]]


def test_concurrency_limit_caps_a_batch_and_one_is_sequential():
    sts = plan("a = add(1, 2)\nb = add(3, 4)\nc = add(5, 6)")
    assert ordinals(plan_batches(sts, 2)) == [[0, 1], [2]]
    assert ordinals(plan_batches(sts, 1)) == [[0], [1], [2]]


def test_write_after_read_and_write_after_write_split():
    war = plan("y = add(x, 1)\nx = add(2, 2)")
    assert ordinals(plan_batches(war, None)) == [[0], [1]]
    waw = plan("x = add(1, 1)\nx = add(2, 2)")
    assert ordinals(plan_batches(waw, None)) == [[0], [1]]


def test_method_call_on_a_name_counts_as_a_write_to_it():
    sts = plan("a = len(items)\nb = items.count(1)")
    assert ordinals(plan_batches(sts, None)) == [[0], [1]]


def test_method_call_through_a_read_chain_writes_the_root_name():
    sts = plan("a = len(items)\nitems.items.append(1)")
    assert ordinals(plan_batches(sts, None)) == [[0], [1]]


def test_a_read_adds_the_object_names_to_the_statements_reads():
    sts = plan("items.append(1)\nb = items.index")
    assert ordinals(plan_batches(sts, None)) == [[0], [1]]


def test_reads_writes_trace_aliases_through_reads_and_get():
    from atomic_agentic.utils.statements import _reads_writes

    through_read = _reads_writes(one("x = d.items.append(1)"))
    assert through_read == ({"d"}, {"x", "d"})
    through_get = _reads_writes(one("x = d.get(1).append(2)"))
    assert through_get == ({"d"}, {"x", "d"})
    plain_read = _reads_writes(one("x = d.index + 1"))
    assert plain_read == ({"d"}, {"x"})


def test_bare_calls_are_ordinary_statements_and_return_runs_alone():
    sts = plan("a = add(1, 2)\nlog('x')\nb = add(3, 4)\n__result__ = a")
    assert ordinals(plan_batches(sts, None)) == [[0, 1, 2], [3]]
    two = plan("log('x')\nlog('y')")
    assert ordinals(plan_batches(two, None)) == [[0, 1]]


def test_result_statement_is_alone_even_without_dependencies():
    sts = plan("__result__ = 5")
    assert ordinals(plan_batches(sts, None)) == [[0]]
    sts = plan("a = add(1, 2)\n__result__ = 5")
    assert ordinals(plan_batches(sts, None)) == [[0], [1]]


def test_result_statement_closes_its_batch():
    from dataclasses import replace

    sts = [
        one("a = add(1, 2)"),
        replace(one("__result__ = 5"), ordinal=1),
        replace(one("b = add(3, 4)"), ordinal=2),
    ]
    assert ordinals(plan_batches(sts, None)) == [[0], [1], [2]]


def test_packing_is_contiguous_in_source_order():
    sts = plan("a = add(1, 1)\nb = add(a, 1)\nc = add(b, 1)\nd = add(9, 9)")
    assert ordinals(plan_batches(sts, None)) == [[0], [1], [2, 3]]


def test_self_modifying_statement_is_legal_alone_and_blocks_a_reader():
    alone = plan("x = add(x, 1)")
    assert ordinals(plan_batches(alone, None)) == [[0]]
    sts = plan("x = add(x, 1)\ny = add(x, 2)")
    assert ordinals(plan_batches(sts, None)) == [[0], [1]]


def test_write_after_write_to_the_same_target_splits():
    sts = plan("x = add(1, 1)\nx = mul(2, 2)")
    assert ordinals(plan_batches(sts, None)) == [[0], [1]]


def test_read_after_write_splits():
    sts = plan("x = add(1, 1)\ny = add(x, 1)")
    assert ordinals(plan_batches(sts, None)) == [[0], [1]]


def test_a_method_receiver_written_conflicts_with_a_reader():
    sts = plan("items.append(1)\nn = len(items)")
    assert ordinals(plan_batches(sts, None)) == [[0], [1]]
    sts = plan("a = items.pop()\nb = len(items)")
    assert ordinals(plan_batches(sts, None)) == [[0], [1]]


def test_a_bare_call_and_a_return_each_run_alone():
    assert ordinals(plan_batches(plan("log('x')"), None)) == [[0]]
    sts = plan("a = add(1, 2)\nb = add(3, 4)\n__result__ = a")
    assert ordinals(plan_batches(sts, None)) == [[0, 1], [2]]


def test_a_full_batch_splits_at_the_concurrency_limit():
    sts = plan("a = add(1, 1)\nb = add(2, 2)\nc = add(3, 3)\nd = add(4, 4)")
    assert ordinals(plan_batches(sts, 3)) == [[0, 1, 2], [3]]


def test_a_missing_tool_in_the_mapping_is_a_failed_step():
    out = run_statement(one("x = add(1, 2)"), {}, {})
    assert out.status == "failed"
    assert isinstance(out.steps[0].error, KeyError)
    out = asyncio.run(async_run_statement(one("x = add(1, 2)"), {}, {}))
    assert out.status == "failed" and isinstance(out.steps[0].error, KeyError)


# ----------------------------------------------------------------------- #
# render
# ----------------------------------------------------------------------- #
def test_failure_note_single_and_multi_step():
    single = run_statement(one("x = boom(1)"), {}, TOOLS)
    assert render_statement_failure(single).startswith("x = boom(1)  # FAILED: ")
    multi = run_statement(one("x = add(mul(2, 3), boom(1))"), {}, TOOLS)
    note = render_statement_failure(multi)
    assert "# sub-step `boom(1)` failed:" in note
    assert "# sub-steps that already ran: `mul(2, 3)` -> 6" in note


def test_failure_note_shows_expanded_source_not_scratch_names():
    failed = run_statement(one("x = add(1, boom(mul(2, 3)))"), {}, TOOLS)
    note = render_statement_failure(failed)
    assert "_SUB_" not in note
    assert "# sub-step `boom(mul(2, 3))` failed:" in note
    assert "# sub-steps that already ran: `mul(2, 3)` -> 6" in note


def test_render_statements_done_and_failed():
    done = run_statement(one("a = add(1, 2)"), {}, TOOLS)
    failed = run_statement(one("b = boom(1)"), {}, TOOLS)
    lines = render_statements([done, failed]).split("\n")
    assert lines[0] == "a = add(1, 2)"
    assert lines[1].startswith("b = boom(1)  # FAILED")
    assert len(lines) == 2


def _read_statement(status: str) -> Statement:
    step = Step(
        kind="tool", tool=ATTR_ALIAS, args=(ast.parse("x", mode="eval").body, "y"),
        kwargs=None, status=status
    )
    return Statement(ordinal=0, source="x.y", target="z", steps=(step,))


def test_a_read_step_is_not_a_planned_or_used_call():
    assert planned_calls(_read_statement("not_run")) == 0
    assert calls_used([_read_statement("ran")]) == 0
    assert calls_used([_read_statement("failed")]) == 0
