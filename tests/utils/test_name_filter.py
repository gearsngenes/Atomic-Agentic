from __future__ import annotations

import pytest

from atomic_agentic.utils.core import apply_name_filter, validate_name_filter


class TestValidateNameFilterNeverStripsNames:
    def test_include_names_are_stored_as_given(self) -> None:
        include, exclude = validate_name_filter(["a", "ｂ"], None)

        assert include == frozenset({"a", "b"})
        assert exclude is None

    def test_exclude_names_are_stored_as_given(self) -> None:
        include, exclude = validate_name_filter(None, ["b", "c"])

        assert include is None
        assert exclude == frozenset({"b", "c"})

    @pytest.mark.parametrize("padded", ["  a ", " a", "a  "])
    def test_padded_entry_raises(self, padded: str) -> None:
        with pytest.raises(ValueError, match="without surrounding whitespace"):
            validate_name_filter([padded], None)
        with pytest.raises(ValueError, match="without surrounding whitespace"):
            validate_name_filter(None, [padded])

    def test_overlap_is_detected_on_normalized_names(self) -> None:
        with pytest.raises(ValueError, match="overlap"):
            validate_name_filter(["a"], ["ａ"])

    def test_non_list_raises_type_error(self) -> None:
        with pytest.raises(TypeError, match="list of strings"):
            validate_name_filter("a", None)  # type: ignore[arg-type]

    def test_blank_entries_still_rejected(self) -> None:
        with pytest.raises(ValueError, match="non-empty strings"):
            validate_name_filter(["  "], None)
        with pytest.raises(ValueError, match="non-empty strings"):
            validate_name_filter([""], None)

COMP = "\u0c15\u0c48"
DEC = "\u0c15\u0c46\u0c56"


class TestNfkcInsensitiveFilter:
    def test_include_entry_matches_the_other_spelling(self) -> None:
        include, exclude = validate_name_filter([DEC], None)
        assert apply_name_filter({COMP: 1, "b": 2}, include, exclude) == {COMP: 1}
        include, exclude = validate_name_filter([COMP], None)
        assert apply_name_filter({DEC: 1, "b": 2}, include, exclude) == {DEC: 1}

    def test_exclude_entry_matches_the_other_spelling(self) -> None:
        include, exclude = validate_name_filter(None, [DEC])
        assert apply_name_filter({COMP: 1, "b": 2}, include, exclude) == {"b": 2}

    def test_overlap_sees_both_spellings(self) -> None:
        with pytest.raises(ValueError, match="overlap"):
            validate_name_filter([COMP], [DEC])
