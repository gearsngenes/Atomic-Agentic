from __future__ import annotations

from typing import Any

import pytest

from atomic_agentic.utils.core import best_effort_copy, check_text, check_text_list, find_non_data


class TestFindNonData:
    class Thing:
        pass

    @pytest.mark.parametrize("value", [int, Thing, [1, Thing], {"k": (Thing,)}, {Thing}])
    def test_a_class_is_not_data_alone_or_inside_a_container(self, value: Any) -> None:
        assert "a class" in find_non_data(value)

    @pytest.mark.parametrize("value", [1, "a", None, [1, {"k": (2, 3)}], Thing(), range(3)])
    def test_plain_values_are_data(self, value: Any) -> None:
        assert find_non_data(value) is None

    def test_a_function_is_still_not_data(self) -> None:
        assert "callable" in find_non_data(len)


class TestCheckText:
    def test_returns_the_stripped_text(self) -> None:
        assert check_text("  hi \n", "label") == "hi"

    @pytest.mark.parametrize("bad", [None, 5, b"x", ["a"]])
    def test_a_non_str_raises_type_error_with_the_label_and_type(self, bad: object) -> None:
        with pytest.raises(TypeError, match=rf"my label.*{type(bad).__name__}"):
            check_text(bad, "my label")

    @pytest.mark.parametrize("bad", ["", "   ", "\n\t"])
    def test_blank_text_raises_value_error_with_the_label(self, bad: str) -> None:
        with pytest.raises(ValueError, match="my label"):
            check_text(bad, "my label")


class TestCheckTextList:
    def test_returns_a_tuple_of_stripped_texts(self) -> None:
        assert check_text_list([" a ", "b"], "label") == ("a", "b")
        assert check_text_list((" a ", "b"), "label") == ("a", "b")

    @pytest.mark.parametrize("empty", [[], ()])
    def test_an_empty_list_or_tuple_is_allowed(self, empty: object) -> None:
        assert check_text_list(empty, "label") == ()

    @pytest.mark.parametrize("bad", ["abc", None, 5, {"a"}, {"a": 1}])
    def test_anything_but_a_list_or_tuple_raises_type_error(self, bad: object) -> None:
        with pytest.raises(TypeError, match="my label"):
            check_text_list(bad, "my label")

    def test_a_non_str_item_raises_type_error_with_its_position(self) -> None:
        with pytest.raises(TypeError, match=r"my label\[1\]"):
            check_text_list(["ok", 5], "my label")

    def test_a_blank_item_raises_value_error_with_its_position(self) -> None:
        with pytest.raises(ValueError, match=r"my label\[1\]"):
            check_text_list(["ok", " "], "my label")


class _NoDeepCopy:
    def __deepcopy__(self, memo):
        raise RuntimeError("no deep copy")


class _NoCopy(_NoDeepCopy):
    def __copy__(self):
        raise RuntimeError("no copy")


class TestBestEffortCopy:
    def test_a_value_nested_too_deeply_is_shallow_copied_not_raised(self) -> None:
        nested: list = []
        for _ in range(5000):
            nested = [nested]

        copied = best_effort_copy("v", nested, {})

        assert isinstance(copied, list) and len(copied) == 1

    def test_deep_copy_is_equal_and_independent(self) -> None:
        original = {"a": [1, [2]]}

        copied = best_effort_copy("v", original, {})

        assert copied == original and copied is not original
        assert copied["a"][1] is not original["a"][1]

    def test_a_shared_memo_keeps_two_names_on_one_object(self) -> None:
        shared, memo = [1], {}

        assert best_effort_copy("a", shared, memo) is best_effort_copy("b", shared, memo)

    def test_an_uncopyable_object_is_shared_without_a_warning_when_it_copies_shallow(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        original = _NoDeepCopy()

        with caplog.at_level("DEBUG", logger="atomic_agentic.utils.core"):
            copied = best_effort_copy("v", original, {})

        assert isinstance(copied, _NoDeepCopy) and copied is not original
        assert [r.levelname for r in caplog.records] == ["DEBUG"]

    def test_containers_are_rebuilt_around_an_uncopyable_leaf(self) -> None:
        leaf = _NoCopy()
        original = {"items": [1, [2], leaf], "pair": (leaf, [3])}

        copied = best_effort_copy("v", original, {})

        assert copied is not original and copied["items"] is not original["items"]
        assert copied["items"][1] is not original["items"][1]
        assert copied["items"][2] is leaf and copied["pair"][0] is leaf
        assert copied["pair"][1] is not original["pair"][1]

    def test_a_named_tuple_stays_one(self) -> None:
        from collections import namedtuple

        point = namedtuple("point", "x y")
        original = point(_NoCopy(), [1])

        copied = best_effort_copy("v", original, {})

        assert type(copied) is point and copied.y is not original.y

    def test_a_self_containing_list_ends(self) -> None:
        original: list = [_NoCopy()]
        original.append(original)

        copied = best_effort_copy("v", original, {})

        assert copied is not original and copied[1] is copied

    def test_a_failed_copy_leaves_nothing_half_built_in_the_memo(self) -> None:
        memo: dict = {}
        leaf = _NoCopy()
        holder = [[1], leaf]

        best_effort_copy("a", holder, memo)

        assert id(holder) in memo and memo[id(holder)] is not holder
        assert all(value is not leaf or key == id(leaf) for key, value in memo.items())

    def test_two_names_on_one_object_share_the_copy_after_a_fallback(self) -> None:
        holder, memo = [_NoCopy()], {}

        assert best_effort_copy("a", holder, memo) is best_effort_copy("b", holder, memo)

    def test_the_original_with_a_warning_when_both_fail(self, caplog: pytest.LogCaptureFixture) -> None:
        original = _NoCopy()

        with caplog.at_level("DEBUG", logger="atomic_agentic.utils.core"):
            copied = best_effort_copy("v", original, {})

        assert copied is original
        assert [r.levelname for r in caplog.records] == ["DEBUG", "WARNING"]
        assert "'v'" in caplog.records[-1].message
