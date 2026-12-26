from __future__ import annotations

import ast
import builtins

import pytest

import atomic_agentic.constants.agents as agent_constants

from atomic_agentic.constants.sandbox import (
    ALIAS_RETURNING_ATTR_METHODS,
    ALLOWED_PY_BUILTINS,
    BUILTIN_TYPE_MEMBERS,
    CODE_ATTRS,
    CODE_FILE_ATTRS,
    FILE_ATTRS,
    STATEMENT_ATTRS,
)
from atomic_agentic.constants.agents import (
    ATTR_ALIAS,
    CODE_FENCE_PATTERN,
    EMBEDDED_CODE_FENCE_PATTERN,
    DUNDER_ATTRIBUTE_PATTERN,
    FRAME_SUBJECTS,
    KWARGS_UNPACK_KEY,
    LEADING_CODE_FENCE_PATTERN,
    PY_BUILTIN_ALIAS,
    PY_BUILTIN_NAMES,
    RESERVED_SCRIPT_NAMES,
    SELF_ASK_FINAL_SCHEMA_TEMPLATE,
    SELF_ASK_ROUND_SCHEMA_TEMPLATE,
    SELF_ASK_STOP_EARLY_ROUND_SCHEMA_TEMPLATE,
    STOP_EARLY_SCHEMA_TEMPLATE,
    SUB_NAME_PREFIX,
    TASK_RESULT_PREFIX,
    TRAILING_CODE_FENCE_PATTERN,
    UNSUPPORTED_EXPR_LABELS,
)


class TestScriptAgentSentinelLiterals:
    def test_reserved_call_sentinels(self) -> None:
        assert PY_BUILTIN_ALIAS == "py_builtin"
        assert ATTR_ALIAS == "__attr__"

    def test_reserved_script_names_are_the_framework_names(self) -> None:
        assert RESERVED_SCRIPT_NAMES == {"py_builtin", "__attr__", "__result__", "__builtins__"}
        assert "attr_call" not in RESERVED_SCRIPT_NAMES

    def test_py_builtin_names_cover_every_real_builtin(self) -> None:
        assert {"open", "__import__"} <= PY_BUILTIN_NAMES
        assert "__class__" not in PY_BUILTIN_NAMES

    def test_py_builtin_names_is_a_frozen_literal_covering_the_interpreter(self) -> None:
        import builtins

        ipython_only = {"display", "get_ipython", "__IPYTHON__"}
        assert isinstance(PY_BUILTIN_NAMES, frozenset)
        assert set(dir(builtins)) - ipython_only <= PY_BUILTIN_NAMES
        assert {"exit", "help", "id", "input", "PythonFinalizationError", "aiter"} <= PY_BUILTIN_NAMES
        assert not ipython_only & PY_BUILTIN_NAMES

    def test_reserved_name_prefixes(self) -> None:
        assert SUB_NAME_PREFIX == "_SUB_"
        assert TASK_RESULT_PREFIX == "task_result_"

    def test_kwargs_unpack_key_is_not_a_valid_identifier(self) -> None:
        assert KWARGS_UNPACK_KEY == "**"
        assert not KWARGS_UNPACK_KEY.isidentifier()


class TestAllowedPyBuiltins:
    def test_is_a_non_empty_frozenset(self) -> None:
        assert isinstance(ALLOWED_PY_BUILTINS, frozenset)
        assert ALLOWED_PY_BUILTINS

    def test_every_name_is_a_real_builtin(self) -> None:
        for name in ALLOWED_PY_BUILTINS:
            assert hasattr(builtins, name), name

    def test_excludes_dangerous_and_underscore_builtins(self) -> None:
        for name in ("eval", "exec", "open", "getattr", "object", "super"):
            assert name not in ALLOWED_PY_BUILTINS
        assert not [n for n in ALLOWED_PY_BUILTINS if n.startswith("_")]
        for name in dir(builtins):
            if name.startswith("_"):
                assert name not in ALLOWED_PY_BUILTINS


class TestDunderAttributePattern:
    def test_matches_dunder_names(self) -> None:
        assert DUNDER_ATTRIBUTE_PATTERN.fullmatch("__class__")
        assert DUNDER_ATTRIBUTE_PATTERN.fullmatch("__x__")

    def test_does_not_match_non_dunder_names(self) -> None:
        assert not DUNDER_ATTRIBUTE_PATTERN.fullmatch("_private")
        assert not DUNDER_ATTRIBUTE_PATTERN.fullmatch("public")


class TestCodeFencePatterns:
    def test_code_fence_pattern_matches_full_block(self) -> None:
        match = CODE_FENCE_PATTERN.match("```python\nx = 1\n```")
        assert match is not None
        assert match.group(1) == "x = 1"

    def test_embedded_pattern_finds_each_fenced_block_with_prose_around_it(self) -> None:
        text = "intro\n```python\nx = 1\n```\nmiddle\n```\ny = 2\n```\noutro"
        assert EMBEDDED_CODE_FENCE_PATTERN.findall(text) == ["x = 1", "y = 2"]

    def test_embedded_pattern_needs_the_closing_fence_on_its_own_line(self) -> None:
        assert EMBEDDED_CODE_FENCE_PATTERN.findall("```python\nx = '```'\n```") == ["x = '```'"]

    def test_leading_code_fence_pattern_matches_only_leading_half(self) -> None:
        assert LEADING_CODE_FENCE_PATTERN.match("```python\nx = 1")
        assert not TRAILING_CODE_FENCE_PATTERN.match("```python\nx = 1")

    def test_trailing_code_fence_pattern_matches_only_trailing_half(self) -> None:
        assert TRAILING_CODE_FENCE_PATTERN.search("x = 1\n```")
        assert not LEADING_CODE_FENCE_PATTERN.match("x = 1\n```")


class TestUnsupportedExprLabels:
    def test_covers_exactly_the_rejected_binding_introducing_expression_types(self) -> None:
        assert set(UNSUPPORTED_EXPR_LABELS.keys()) == {
            ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.Lambda,
            ast.NamedExpr, ast.Yield, ast.YieldFrom, ast.IfExp,
        }

    def test_labels_are_non_empty_strings(self) -> None:
        for label in UNSUPPORTED_EXPR_LABELS.values():
            assert isinstance(label, str) and label.strip()


class TestFrameSubjects:
    def test_values_and_order(self) -> None:
        assert FRAME_SUBJECTS == (
            "RUNTIME CONTEXT",
            "USER TASK PROMPT",
            "THOUGHTS",
            "STEPS",
            "TOOL-CALLING INSTRUCTIONS",
            "PYTHON SANDBOX",
            "PLAN-ASK INSTRUCTIONS",
            "SELF-ASK INSTRUCTIONS",
            "USER-DEFINED INSTRUCTIONS",
            "USER-DEFINED THINKING INSTRUCTIONS",
            "SUMMARY OF EARLIER TURNS",
            "EARLIER WORK",
        )

    def test_is_a_tuple_of_unique_uppercase_single_line_strings(self) -> None:
        assert isinstance(FRAME_SUBJECTS, tuple)
        assert len(set(FRAME_SUBJECTS)) == len(FRAME_SUBJECTS)
        for subject in FRAME_SUBJECTS:
            assert isinstance(subject, str)
            assert subject == subject.upper()
            assert subject.strip() == subject and "\n" not in subject

    def test_removed_marker_constants_are_gone(self) -> None:
        for name in (
            "CONTEXT_START", "CONTEXT_END", "TASK_PROMPT_START", "TASK_PROMPT_END",
            "THOUGHTS_START", "THOUGHTS_END",
            "THINKING_INSTRUCTIONS_START", "THINKING_INSTRUCTIONS_END",
        ):
            assert not hasattr(agent_constants, name)
            assert name not in agent_constants.__all__

    def test_exported(self) -> None:
        for name in (
            "FRAME_SUBJECTS",
            "STOP_EARLY_SCHEMA_TEMPLATE",
        ):
            assert name in agent_constants.__all__


class TestStopEarlySchemaTemplate:
    def test_properties_are_exactly_the_two_wrapper_keys(self) -> None:
        # ScratchpadAgent reads these two keys as literals; pin them here.
        assert set(STOP_EARLY_SCHEMA_TEMPLATE["properties"]) == {
            "thought", "more_thinking_required",
        }

    def test_both_required_and_no_extra_properties(self) -> None:
        assert STOP_EARLY_SCHEMA_TEMPLATE["required"] == ["thought", "more_thinking_required"]
        assert STOP_EARLY_SCHEMA_TEMPLATE["additionalProperties"] is False

    def test_flag_is_a_described_boolean(self) -> None:
        flag = STOP_EARLY_SCHEMA_TEMPLATE["properties"]["more_thinking_required"]
        assert flag["type"] == "boolean"
        assert flag["description"].strip()

    def test_thought_entry_is_a_described_string(self) -> None:
        thought = STOP_EARLY_SCHEMA_TEMPLATE["properties"]["thought"]
        assert thought["type"] == "string"
        assert thought["description"].strip()

    def test_unsafe_schema_keys_constant_is_gone(self) -> None:
        assert not hasattr(agent_constants, "STOP_EARLY_UNSAFE_SCHEMA_KEYS")
        assert "STOP_EARLY_UNSAFE_SCHEMA_KEYS" not in agent_constants.__all__


class TestThinkingRoundsParamRemoved:
    def test_constant_is_gone(self) -> None:
        assert not hasattr(agent_constants, "THINKING_ROUNDS_PARAM")
        assert "THINKING_ROUNDS_PARAM" not in agent_constants.__all__


class TestAttrMethodTable:
    def test_the_mutate_names_of_each_builtin_type(self) -> None:
        assert BUILTIN_TYPE_MEMBERS[list][1] == {"append", "extend", "insert", "pop", "remove", "reverse", "sort"}
        assert BUILTIN_TYPE_MEMBERS[dict][1] == {"pop", "setdefault", "update"}
        assert BUILTIN_TYPE_MEMBERS[set][1] == {"add", "discard", "remove", "update"}
        for owner in (str, bytes, int, bool, float, tuple, frozenset):
            assert not BUILTIN_TYPE_MEMBERS[owner][1]

    def test_no_table_entry_has_a_dunder_or_format_method(self) -> None:
        for read, mutate in BUILTIN_TYPE_MEMBERS.values():
            assert not any(m.startswith("_") for m in read | mutate)
        assert not {"format", "format_map"} & (BUILTIN_TYPE_MEMBERS[str][0] | BUILTIN_TYPE_MEMBERS[str][1])

    def test_no_name_is_in_both_sets_of_a_type(self) -> None:
        assert not any(read & mutate for read, mutate in BUILTIN_TYPE_MEMBERS.values())

    @pytest.mark.parametrize("tables", [STATEMENT_ATTRS, CODE_ATTRS, FILE_ATTRS, CODE_FILE_ATTRS])
    def test_read_only_is_the_table_without_the_mutating_names_and_none_is_empty(self, tables: dict) -> None:
        assert tables["none"] == {}
        assert set(tables["read_only"]) == set(tables["read_mutate"])
        for owner, names in tables["read_mutate"].items():
            assert tables["read_only"][owner] <= names
            assert all(isinstance(n, str) for n in names)

    def test_the_names_of_each_level_are_unchanged(self) -> None:
        read_only = STATEMENT_ATTRS["read_only"]
        assert read_only[list] == {"copy", "count", "index"}
        assert read_only[dict] == {"copy", "get", "items", "keys", "values"}
        assert read_only[set] == {"copy", "difference", "intersection", "issubset", "issuperset", "symmetric_difference", "union"}
        code = CODE_ATTRS["read_mutate"]
        assert code[BaseException] == {"args", "add_note"} and code[StopIteration] == {"value"}
        assert code[ExceptionGroup] == {"exceptions", "message", "split", "subgroup"}
        assert code[property] == {"setter", "deleter"}
        assert CODE_ATTRS["read_only"][BaseException] == {"args"}
        assert CODE_FILE_ATTRS["read_mutate"][OSError] == {"errno", "strerror", "filename", "filename2"}
        file_write = {"flush", "truncate", "writable", "write", "writelines"}
        file_read = {"close", "read", "readable", "readline", "readlines", "seek", "seekable", "tell"}
        for owner, names in FILE_ATTRS["read_mutate"].items():
            assert names == file_read | file_write
            assert FILE_ATTRS["read_only"][owner] == file_read


class TestSelfAskSchemaTemplates:
    ALL = (
        SELF_ASK_ROUND_SCHEMA_TEMPLATE,
        SELF_ASK_STOP_EARLY_ROUND_SCHEMA_TEMPLATE,
        SELF_ASK_FINAL_SCHEMA_TEMPLATE,
    )

    def test_the_three_are_exported(self) -> None:
        for name in (
            "SELF_ASK_ROUND_SCHEMA_TEMPLATE",
            "SELF_ASK_STOP_EARLY_ROUND_SCHEMA_TEMPLATE",
            "SELF_ASK_FINAL_SCHEMA_TEMPLATE",
        ):
            assert name in agent_constants.__all__

    @pytest.mark.parametrize("schema", ALL)
    def test_each_is_a_closed_object_with_string_response_first(self, schema: dict) -> None:
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False
        assert list(schema["properties"])[0] == "response"
        assert schema["properties"]["response"]["type"] == "string"

    def test_the_round_schema_requires_a_string_followup_after_response(self) -> None:
        schema = SELF_ASK_ROUND_SCHEMA_TEMPLATE

        assert list(schema["properties"]) == ["response", "followup"]
        assert schema["required"] == ["response", "followup"]
        assert schema["properties"]["followup"]["type"] == "string"

    def test_the_stop_early_round_schema_allows_a_null_followup(self) -> None:
        schema = SELF_ASK_STOP_EARLY_ROUND_SCHEMA_TEMPLATE

        assert list(schema["properties"]) == ["response", "followup"]
        assert schema["required"] == ["response", "followup"]
        assert schema["properties"]["followup"]["type"] == ["string", "null"]

    def test_the_final_schema_has_response_only(self) -> None:
        schema = SELF_ASK_FINAL_SCHEMA_TEMPLATE

        assert set(schema["properties"]) == {"response"}
        assert schema["required"] == ["response"]

    @pytest.mark.parametrize("schema", ALL)
    def test_descriptions_are_non_empty(self, schema: dict) -> None:
        for prop in schema["properties"].values():
            assert prop["description"].strip()


class TestClassDunders:
    def test_every_name_has_the_dunder_shape_and_the_refused_hooks_are_absent(self) -> None:
        from atomic_agentic.constants.sandbox import CLASS_DUNDERS

        assert all(agent_constants.DUNDER_ATTRIBUTE_PATTERN.fullmatch(n) for n in CLASS_DUNDERS)
        assert not CLASS_DUNDERS & {
            "__del__", "__init_subclass__", "__set_name__", "__getattribute__", "__copy__", "__deepcopy__",
            "__reduce__", "__reduce_ex__", "__getstate__", "__setstate__", "__class_getitem__",
            "__instancecheck__", "__subclasscheck__", "__prepare__", "__slots__", "__doc__",
            "__module__", "__qualname__", "__dir__", "__sizeof__",
            "__getattr__", "__setattr__", "__delattr__",
        }

    def test_the_operator_families_are_generated(self) -> None:
        from atomic_agentic.constants.sandbox import CLASS_DUNDERS

        assert {"__add__", "__radd__", "__iadd__", "__divmod__", "__rdivmod__", "__ror__", "__imatmul__"} <= CLASS_DUNDERS
        assert "__idivmod__" not in CLASS_DUNDERS


class TestClassDunders:
    def test_one_fixed_set_holds_the_framework_touch_and_script_only_names_and_not_the_refused(self) -> None:
        from atomic_agentic.constants import sandbox as constants

        assert {"__new__", "__hash__", "__eq__", "__repr__", "__str__", "__getitem__", "__init__", "__add__",
                "__lt__", "__len__", "__iter__", "__call__"} <= constants.CLASS_DUNDERS
        assert not {"__getattr__", "__setattr__", "__getattribute__", "__del__", "__deepcopy__",
                    "__reduce__", "__init_subclass__", "__slots__"} & constants.CLASS_DUNDERS
        assert not hasattr(constants, "FRAMEWORK_REACHABLE_DUNDERS") and not hasattr(constants, "SCRIPT_ONLY_DUNDERS")

    def test_super_is_a_codeact_builtin_only(self) -> None:
        from atomic_agentic.constants.sandbox import CODE_BUILTINS, STATEMENT_BUILTINS

        assert "super" in CODE_BUILTINS["standard"] and "super" not in STATEMENT_BUILTINS["file"]
