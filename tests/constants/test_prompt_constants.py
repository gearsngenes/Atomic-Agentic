from __future__ import annotations

import importlib
import re
import string

import pytest

import atomic_agentic.constants.agents as agent_constants
import atomic_agentic.constants.prompts as prompt_constants
from atomic_agentic.constants.agents import FRAME_SUBJECTS
from atomic_agentic.constants.prompts import (
    CODEACT_PROMPT,
    DEFAULT_INSTRUCTIONS,
    SANDBOX_BUILTINS,
    SANDBOX_EXCEPTIONS,
    SANDBOX_NO_BUILTINS,
    SANDBOX_NO_TOOLS,
    SANDBOX_NO_TYPES,
    SANDBOX_PREAMBLE,
    SANDBOX_REFUSAL,
    SANDBOX_TOOLS,
    SANDBOX_TYPES,
    SANDBOX_TYPES_READ_ONLY,
    SANDBOX_USER_TYPES,
    LAST_STATEMENT_NOTICE,
    STATEMENT_DIRECTIVE,
    STATEMENT_RETRY_DIRECTIVE,
    PLAN_COMPLETED_HEADING,
    PLAN_REJECTION_NOTICE,
    PLAN_ROUND_HEADING,
    STATEMENT_COMPLETED_HEADING,
    STATEMENT_FAILED_HEADING,
    STATEMENT_REJECTION_NOTICE,
    DEFAULT_PRE_INVOKE,
    DEFAULT_THINKING_INSTRUCTIONS,
    ONESHOT_PLANNER_PROMPT,
    REACTOR_PROMPT,
    REPLY_DIRECTIVE,
    STOP_EARLY_PROMPT_SECTION,
    THINKING_DIRECTIVE,
)
from atomic_agentic.models.agents.script_models import ScriptAttempt
from atomic_agentic.utils.agents import render_attempt_failure
from atomic_agentic.utils.rendering import elide_markers

ROUND_MESSAGE_NAMES = (
    "PLAN_REJECTION_NOTICE",
    "STATEMENT_REJECTION_NOTICE",
    "PLAN_DIRECTIVE",
    "PLAN_LIMIT_LINE",
    "PLAN_REPAIR_DIRECTIVE",
    "PLAN_REPAIR_REMAINING",
    "STATEMENT_DIRECTIVE",
    "STATEMENT_RETRY_DIRECTIVE",
    "STATEMENTS_REMAINING_LINE",
    "LAST_STATEMENT_NOTICE",
    "PLAN_COMPLETED_HEADING",
    "PLAN_ROUND_HEADING",
    "STATEMENT_COMPLETED_HEADING",
    "STATEMENT_FAILED_HEADING",
    "NOTHING_COMPLETED",
    "FAILED_STATEMENT_NOTE",
)

EXPECTED_NAMES = {
    "CONTEXT_PREAMBLE",
    "TOOL_CONTEXT_PREAMBLE",
    "TOOLS_PREAMBLE",
    "INSTRUCTIONS_PRECEDENCE",
    "SANDBOX_PREAMBLE",
    "CODEACT_PROMPT",
    "CODEACT_SANDBOX_PREAMBLE",
    "CODEACT_REJECTION_NOTICE",
    "CODEACT_DIRECTIVE",
    "CODEACT_REWRITE_DIRECTIVE",
    "CODEACT_FAILED_SCRIPT",
    "CODEACT_TRACEBACK",
    "CODEACT_OUTPUT",
    "CODEACT_OUTPUT_CUT",
    "SANDBOX_BUILTINS",
    "SANDBOX_NO_BUILTINS",
    "SANDBOX_TOOLS",
    "SANDBOX_NO_TOOLS",
    "SANDBOX_EXCEPTIONS",
    "SANDBOX_EXCEPTION_ARGS",
    "SANDBOX_TYPES",
    "SANDBOX_TYPES_READ_ONLY",
    "SANDBOX_NO_TYPES",
    "SANDBOX_USER_TYPES",
    "SANDBOX_NAMES_LINE",
    "SANDBOX_BUILTIN_EXTRA",
    "SANDBOX_IMPORTS",
    "SANDBOX_DEFINED_CLASSES",
    "SANDBOX_FILE_OBJECTS",
    "SANDBOX_REFUSAL",
    "EMPTY_MESSAGE",
    "SUMMARY_REQUEST",
    "EARLIER_WORK_FRAME_NAME",
    "SUMMARY_FRAME_NAME",
    "THINKING_DIRECTIVE",
    "REPLY_DIRECTIVE",
    "QUESTION_LABEL",
    "PLAN_ASK_PROMPT",
    "STOP_EARLY_PROMPT_SECTION",
    "THINKING_INSTRUCTIONS_PRECEDENCE",
    "SELF_ASK_PROMPT",
    "SELF_ASK_STOP_EARLY_SECTION",
    "SELF_ASK_AT_MOST_REMAINING_LINE",
    "SELF_ASK_LAST_QUESTION_LINE",
    "DEFAULT_INSTRUCTIONS",
    "DEFAULT_THINKING_INSTRUCTIONS",
    "DEFAULT_ASK_THINKING_INSTRUCTIONS",
    "DEFAULT_PRE_INVOKE",
    "ONESHOT_PLANNER_PROMPT",
    "REACTOR_PROMPT",
    *ROUND_MESSAGE_NAMES,
}


class TestModuleSurface:
    def test_all_is_exactly_the_expected_names(self) -> None:
        assert set(prompt_constants.__all__) == EXPECTED_NAMES
        assert len(prompt_constants.__all__) == len(EXPECTED_NAMES)

    def test_every_exported_name_is_a_non_empty_string(self) -> None:
        for name in prompt_constants.__all__:
            value = getattr(prompt_constants, name)
            assert isinstance(value, str) and value.strip(), name

    def test_moved_names_are_gone_from_agent_constants(self) -> None:
        for name in EXPECTED_NAMES:
            assert not hasattr(agent_constants, name), name
            assert name not in agent_constants.__all__, name

    def test_old_prompts_module_is_gone(self) -> None:
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module("atomic_agentic.agents.prompts")


class TestRoundMessages:
    def test_round_messages_are_strings_in_all(self) -> None:
        for name in ROUND_MESSAGE_NAMES:
            assert name in prompt_constants.__all__
            assert isinstance(getattr(prompt_constants, name), str), name

    def test_tools_preamble_says_tools_not_actions(self) -> None:
        assert "registered tool by its exact name" in prompt_constants.TOOLS_PREAMBLE
        assert "action" not in prompt_constants.TOOLS_PREAMBLE

    def test_limit_lines_say_statements(self) -> None:
        assert "statements" in prompt_constants.PLAN_LIMIT_LINE
        assert "Statements remaining" in prompt_constants.PLAN_REPAIR_REMAINING
        assert "tool calls" not in prompt_constants.PLAN_LIMIT_LINE


class TestSandboxFrameProse:
    def test_templates_carry_their_placeholders(self) -> None:
        assert "{names}" in SANDBOX_BUILTINS
        assert "{preamble}" in SANDBOX_TOOLS and "{tools}" in SANDBOX_TOOLS
        assert "{note}" in SANDBOX_EXCEPTIONS and "{names}" in SANDBOX_EXCEPTIONS
        for text in (SANDBOX_TYPES, SANDBOX_TYPES_READ_ONLY, SANDBOX_USER_TYPES):
            assert "{blocks}" in text
        for text in (SANDBOX_PREAMBLE, SANDBOX_NO_BUILTINS, SANDBOX_NO_TOOLS, SANDBOX_NO_TYPES):
            assert "{" not in text

    def test_section_headers(self) -> None:
        assert SANDBOX_BUILTINS.startswith("# BUILTINS")
        assert SANDBOX_NO_BUILTINS.startswith("# BUILTINS")
        assert SANDBOX_TOOLS.startswith("# TOOLS")
        assert SANDBOX_NO_TOOLS.startswith("# TOOLS")
        for text in (SANDBOX_TYPES, SANDBOX_TYPES_READ_ONLY, SANDBOX_NO_TYPES):
            assert text.startswith("# BUILTIN-TYPE METHODS")
        assert SANDBOX_USER_TYPES.startswith("# USER-DEFINED TYPES")

    def test_tool_context_preamble_carries_the_shared_context_facts(self) -> None:
        text = prompt_constants.TOOL_CONTEXT_PREAMBLE

        assert "readonly" in text and "task_result_i" in text and "not saved" in text
        assert "in place" in text and "not data" in text
        assert "framing" not in text and "====" not in text
        assert "{" not in text.replace("<type>", "").replace("<value>", "")

    def test_refusal_text(self) -> None:
        assert SANDBOX_REFUSAL == "not in the currently available sandbox, try a different strategy"

    def test_removed_builtins_preamble_is_gone(self) -> None:
        assert not hasattr(prompt_constants, "BUILTINS_PREAMBLE")
        assert "BUILTINS_PREAMBLE" not in prompt_constants.__all__

    @pytest.mark.parametrize("prompt", [ONESHOT_PLANNER_PROMPT, REACTOR_PROMPT], ids=["planner", "reactor"])
    def test_family_prompts_name_the_python_sandbox_frame(self, prompt: str) -> None:
        assert "PYTHON SANDBOX" in prompt
        assert "AVAILABLE TOOLS" not in prompt


class TestFamilyPromptsSurviveFraming:
    @pytest.mark.parametrize("prompt", [ONESHOT_PLANNER_PROMPT, REACTOR_PROMPT], ids=["planner", "reactor"])
    def test_no_literal_frame_marker_is_elided_at_render_time(self, prompt: str) -> None:
        assert elide_markers(prompt) == prompt


def _failed_attempt(source: str, message: str) -> ScriptAttempt:
    return ScriptAttempt(source, error=ValueError(message))


class TestFamilyPromptContent:
    @pytest.mark.parametrize("prompt", [ONESHOT_PLANNER_PROMPT, REACTOR_PROMPT], ids=["planner", "reactor"])
    def test_retired_wording_is_gone(self, prompt: str) -> None:
        for phrase in ("Actions remaining", "automatic name", "NOT RUN", "max(1", ".value`)"):
            assert phrase not in prompt, phrase
        assert "action" not in prompt.lower()

    @pytest.mark.parametrize("prompt", [ONESHOT_PLANNER_PROMPT, REACTOR_PROMPT], ids=["planner", "reactor"])
    def test_teaches_value_and_bare_call_rules(self, prompt: str) -> None:
        assert "never a wrapper" not in prompt
        assert ".result" not in prompt and "`.value" not in prompt
        assert "discarded" in prompt

    @pytest.mark.parametrize(
        ("prompt", "rule"),
        [
            (ONESHOT_PLANNER_PROMPT, "a tool name or any Python builtin name"),
            (REACTOR_PROMPT, "a tool name or a Python builtin name"),
        ],
        ids=["planner", "reactor"],
    )
    def test_teaches_builtin_assignment_ban(self, prompt: str, rule: str) -> None:
        assert rule in " ".join(prompt.split())

    @pytest.mark.parametrize("prompt", [ONESHOT_PLANNER_PROMPT, REACTOR_PROMPT], ids=["planner", "reactor"])
    def test_teaches_result_and_never_the_return_statement(self, prompt: str) -> None:
        assert "__result__" in prompt
        assert "`return" not in prompt
        assert "return <" not in prompt and "return None" not in prompt
        assert not re.search(r"^\s*return\b", prompt, re.MULTILINE)

    def test_fixed_directives_say_result_not_return(self) -> None:
        constants = (STATEMENT_DIRECTIVE, STATEMENT_RETRY_DIRECTIVE, LAST_STATEMENT_NOTICE)
        for text in constants:
            assert "return" not in text
        for text in (STATEMENT_DIRECTIVE, LAST_STATEMENT_NOTICE):
            assert "__result__" in text

    def test_reactor_teaches_rounds_budget_and_last_result(self) -> None:
        assert "Statements remaining: R of L" in REACTOR_PROMPT
        assert LAST_STATEMENT_NOTICE.strip() in REACTOR_PROMPT
        assert "round" in REACTOR_PROMPT

    def test_planner_teaches_statements_budget_result_rule_and_guard(self) -> None:
        flat = " ".join(ONESHOT_PLANNER_PROMPT.split())
        assert "costs one of the statements you may run" in flat
        assert "whether or not it calls a tool" in flat
        assert "the WHOLE plan must fit it" in flat
        assert "`__result__` is the response the task expects" in flat
        assert "nothing after it runs" in flat
        assert "`and`/`or` short-circuit" in flat
        assert "`y = x and x.attr` is a valid guard" in flat

    def test_planner_says_a_plan_has_no_error_handling_and_failures_are_repaired(self) -> None:
        flat = " ".join(ONESHOT_PLANNER_PROMPT.split())
        assert "A plan has no error handling" in flat
        assert "`try` and `if` are not statements here" in flat
        assert "A failed statement comes back in a repair round with its error" in flat

    def test_reactor_says_no_conditional_and_or_falls_to_the_right_operand(self) -> None:
        flat = " ".join(REACTOR_PROMPT.split())
        assert "There is no `if` or conditional expression" in flat
        assert "`or` falls to the right operand whenever the left is falsy" in flat

    @pytest.mark.parametrize("prompt", [ONESHOT_PLANNER_PROMPT, REACTOR_PROMPT], ids=["planner", "reactor"])
    def test_names_the_walrus_as_refused(self, prompt: str) -> None:
        assert "walrus (`:=`)" in " ".join(prompt.split())

    @pytest.mark.parametrize("prompt", [ONESHOT_PLANNER_PROMPT, REACTOR_PROMPT], ids=["planner", "reactor"])
    def test_carries_no_retired_claims(self, prompt: str) -> None:
        flat = " ".join(prompt.split()).lower()
        for retired in ("tool call", "at the same time", "sub-step", "concurrency", "fail_fast"):
            assert retired not in flat

    def test_plan_round_heading_is_the_failed_statement_heading(self) -> None:
        assert PLAN_ROUND_HEADING == "# THE STATEMENT THAT FAILED:"
        assert PLAN_ROUND_HEADING in ONESHOT_PLANNER_PROMPT

    def test_the_three_prompts_share_the_runtime_context_sentences(self) -> None:
        def runtime_context(prompt: str) -> str:
            body = prompt.split("# RUNTIME CONTEXT\n", 1)[1].split("\n\n", 1)[0]
            return " ".join(body.split())

        for prompt in (CODEACT_PROMPT, ONESHOT_PLANNER_PROMPT, REACTOR_PROMPT):
            paragraph = runtime_context(prompt)
            assert paragraph.startswith("Context variables are plain names; read them and pass them anywhere.")
            assert "Readonly variables keep their starting values." in paragraph
            assert "`__result__` is the one variable reserved for your final response." in paragraph
            assert "saved" not in paragraph and "scratch" not in paragraph

    def test_prompts_quote_their_steps_headings_exactly(self) -> None:
        for heading in (PLAN_COMPLETED_HEADING, PLAN_ROUND_HEADING):
            assert heading in ONESHOT_PLANNER_PROMPT
        for heading in (STATEMENT_COMPLETED_HEADING, STATEMENT_FAILED_HEADING):
            assert heading in REACTOR_PROMPT
        flat_reactor = " ".join(REACTOR_PROMPT.split())
        flat_planner = " ".join(ONESHOT_PLANNER_PROMPT.split())
        assert STATEMENT_REJECTION_NOTICE.split("\n")[0] in flat_reactor
        assert PLAN_REJECTION_NOTICE.split("\n")[0] in flat_planner

    @pytest.mark.parametrize("prompt", [ONESHOT_PLANNER_PROMPT, REACTOR_PROMPT], ids=["planner", "reactor"])
    def test_quoted_failure_note_equals_the_renderer_output(self, prompt: str) -> None:
        note = render_attempt_failure(_failed_attempt(
            "cake = bake_cake(batter=batter, minutes=250)",
            "minutes out of range",
        ))
        assert note in prompt


class TestStopEarlyPromptSection:
    def test_prompt_section_names_both_fields(self) -> None:
        assert "thought" in STOP_EARLY_PROMPT_SECTION
        assert "more_thinking_required" in STOP_EARLY_PROMPT_SECTION


class TestDirectives:
    def test_are_distinct_non_empty_strings(self) -> None:
        assert THINKING_DIRECTIVE.strip() and REPLY_DIRECTIVE.strip()
        assert THINKING_DIRECTIVE != REPLY_DIRECTIVE

    def test_name_only_listed_frame_subjects(self) -> None:
        # The directives refer to frames by subject; keep text, call sites and
        # FRAME_SUBJECTS in sync.
        for directive in (THINKING_DIRECTIVE, REPLY_DIRECTIVE):
            for subject in ("USER TASK PROMPT", "THOUGHTS"):
                assert subject in directive
                assert subject in FRAME_SUBJECTS


class TestSlotDefaults:
    def test_pre_invoke_default_is_the_identity_template(self) -> None:
        assert DEFAULT_PRE_INVOKE == "{prompt}"

    def test_instruction_defaults_are_distinct_and_non_blank(self) -> None:
        assert DEFAULT_INSTRUCTIONS.strip() and DEFAULT_THINKING_INSTRUCTIONS.strip()
        assert DEFAULT_INSTRUCTIONS != DEFAULT_THINKING_INSTRUCTIONS


class TestAskPromptStructure:
    NO_FIELD_PROMPTS = (
        "PLAN_ASK_PROMPT",
        "SELF_ASK_PROMPT",
        "SELF_ASK_LAST_QUESTION_LINE",
        "THINKING_INSTRUCTIONS_PRECEDENCE",
        "DEFAULT_ASK_THINKING_INSTRUCTIONS",
    )

    @staticmethod
    def _fields(text: str) -> set[str]:
        return {name for _, name, _, _ in string.Formatter().parse(text) if name is not None}

    def test_question_label_is_the_exact_label(self) -> None:
        assert prompt_constants.QUESTION_LABEL == "QUESTION:"

    def test_the_at_most_line_has_exactly_the_remaining_field(self) -> None:
        line = prompt_constants.SELF_ASK_AT_MOST_REMAINING_LINE

        assert self._fields(line) == {"remaining"}
        assert "3" in line.format(remaining=3)
        assert "1 more questions" not in line.format(remaining=1)

    @pytest.mark.parametrize("name", NO_FIELD_PROMPTS)
    def test_no_other_ask_prompt_has_a_format_field(self, name: str) -> None:
        assert self._fields(getattr(prompt_constants, name)) == set()

    def test_the_stop_section_is_never_formatted_and_its_examples_are_valid_json(self) -> None:
        import json
        import re

        text = prompt_constants.SELF_ASK_STOP_EARLY_SECTION
        examples = re.findall(r"^(?:Continuing|Stopping): (\{.*\})$", text, re.M)

        assert len(examples) == 2
        parsed = [json.loads(example) for example in examples]
        assert isinstance(parsed[0]["followup"], str) and parsed[1]["followup"] is None
        assert "{remaining}" not in text

    def test_the_prompts_name_the_label_and_the_reply_keys_the_code_reads(self) -> None:
        self_ask = prompt_constants.SELF_ASK_PROMPT

        assert "QUESTION:" in self_ask and "response" in self_ask and "followup" in self_ask
        assert "null" in prompt_constants.SELF_ASK_STOP_EARLY_SECTION
        assert "QUESTION:" in prompt_constants.PLAN_ASK_PROMPT
        assert "response" in prompt_constants.SELF_ASK_LAST_QUESTION_LINE
