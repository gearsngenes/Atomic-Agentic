from __future__ import annotations

import pytest

from atomic_agentic.utils.core import is_json_value


class Text(str):
    pass


@pytest.mark.parametrize("value", ["a", 1, 1.5, True, None, [1, ["a"]], {"a": {"b": None}}])
def test_json_values_are_accepted(value) -> None:
    assert is_json_value(value)


@pytest.mark.parametrize(
    "value", [(1,), {1: "a"}, float("nan"), float("inf"), Text("a"), {1}, object(), [(1,)]]
)
def test_values_that_would_change_are_rejected(value) -> None:
    assert not is_json_value(value)
