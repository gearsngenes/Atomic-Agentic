"""
SelfAskAgent: the model asks itself each next question, then replies.

The first question is the author's opening question; after each answer the model
writes the next question (its followup). Each round is one structured engine call;
the answers are the THOUGHTS the reply reads.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable
from typing import Any, Callable, Mapping, Optional

from .thinking import ThinkingAgent
from ..constants.agents import (
    SELF_ASK_FINAL_SCHEMA_TEMPLATE,
    SELF_ASK_ROUND_SCHEMA_TEMPLATE,
    SELF_ASK_STOP_EARLY_ROUND_SCHEMA_TEMPLATE,
)
from ..constants.prompts import (
    DEFAULT_ASK_THINKING_INSTRUCTIONS,
    DEFAULT_INSTRUCTIONS,
    DEFAULT_PRE_INVOKE,
    QUESTION_LABEL,
    SELF_ASK_AT_MOST_REMAINING_LINE,
    SELF_ASK_LAST_QUESTION_LINE,
    SELF_ASK_PROMPT,
    SELF_ASK_STOP_EARLY_SECTION,
    THINKING_INSTRUCTIONS_PRECEDENCE,
)
from ..exceptions import AgentError, AgentInvocationError
from ..invokables.atomic_invokable import AtomicInvokable
from ..llm.base import LLMEngine
from ..models.agents.records import LLMRecord
from ..models.agents.tasks import SelfAskTask
from ..models.agents.thoughts import QAThought
from ..utils.agents import check_text
from ..utils.rendering import frame_content, render_qa_thoughts


class SelfAskAgent(ThinkingAgent):
    """
    Ask a question, answer it, let the model write the next one; then reply.

    Phases: ask (the thinking phase; all adaptivity is inside the rounds), reply
    (as a ``BasicAgent`` would, reading the Q/A pairs as THOUGHTS). The first
    question is ``opening_question``, rendered once per invoke; each round's
    structured output carries the answer (``response``) and the next question
    (``followup``). The last round has no followup, so its answer is never
    followed up. Needs an engine that supports structured output.

    ``thinking_rounds`` is the number of Q/A pairs, or the cap when ``stop_early``
    is on (a null followup then ends thinking early); ``0`` skips thinking.
    ``stop_early`` is fixed at construction. ``thinking_rounds`` is a behavioral
    knob, validated like the constructor argument and read live; a change during
    a run is not guarded.

    ``instructions``, ``thinking_instructions`` and ``opening_question`` are each
    rendered once per invoke, and their parameters join the agent's signature in
    that priority order; the base reconciliation applies (a compatible overlap
    merges with a warning, a collision raises). Both slots are read-only.
    ``thinking_instructions`` is the user's part of the thinking system message,
    as on ``PlanAskAgent``. The thinker does not see ``instructions``.
    """

    _TASK_CLS = SelfAskTask

    def __init__(
        self,
        name: str,
        description: str,
        llm_engine: LLMEngine,
        opening_question: str | Callable[..., Any] | AtomicInvokable = "{opening_question}",
        instructions: str | Callable[..., Any] | AtomicInvokable = DEFAULT_INSTRUCTIONS,
        thinking_instructions: str | Callable[..., Any] | AtomicInvokable = DEFAULT_ASK_THINKING_INSTRUCTIONS,
        pre_invoke: str | Callable[..., Any] | AtomicInvokable = DEFAULT_PRE_INVOKE,
        post_invoke: Optional[str | Callable[..., Any] | AtomicInvokable] = None,
        inputs_to_context: Iterable[str] | Mapping[str, str] = (),
        response_to_context: str | Iterable[str] | Mapping[Any, str] = (),
        response_to_post: str | Iterable[str] | Mapping[Any, str] = (),
        use_runtime_context: bool = False,
        record_enabled: bool = True,
        records_window: Optional[int] = None,
        *,
        response_schema: dict[str, Any] | None = None,
        thinking_rounds: int,
        stop_early: bool = False,
    ) -> None:
        """
        Parameters
        ----------
        opening_question : str | Callable | AtomicInvokable
            The question of round 1; defaults to ``"{opening_question}"``, so
            the caller passes the opener as the ``opening_question`` input.
            A string becomes a prompt template, so its ``{placeholder}``s become
            agent inputs; its rendered result must be a non-blank ``str``.
        thinking_instructions : str | Callable | AtomicInvokable
            As on ``PlanAskAgent``; defaults to ``DEFAULT_ASK_THINKING_INSTRUCTIONS``.
        thinking_rounds : int
            Required. The number of Q/A pairs, or the cap under ``stop_early``;
            ``0`` skips thinking.
        stop_early : bool
            Let a null followup end thinking before the cap.

        1. validate ``stop_early`` and set ``thinking_rounds`` (its setter).
        2. coerce the opening question and the thinking instructions through
           ``_slot``, set before ``super().__init__`` because
           ``_extra_parameter_sources``, called inside it, reads them.
        3. build the two output schemas once.
        4. ``super().__init__`` forwards the rest (``BasicAgent`` builds the
           instructions).
        """
        # 1. Validate construction knobs (thinking_rounds through its setter).
        if type(stop_early) is not bool:
            raise AgentError(
                f"{type(self).__name__}.stop_early must be a bool, got "
                f"{type(stop_early).__name__}."
            )
        self.thinking_rounds = thinking_rounds

        # 2. Store the slots the parameter-source hook reads.
        self._opening_question = self._slot(
            opening_question,
            f"{name}_opening_question",
            f"Opening question of agent {name}",
        )
        self._thinking_instructions = self._slot(
            thinking_instructions,
            f"{name}_thinking_instructions",
            f"Thinking instructions of agent {name}",
        )
        self._stop_early = stop_early

        # 3. Output schemas, built once (the module templates stay untouched).
        self._round_output = copy.deepcopy(
            SELF_ASK_STOP_EARLY_ROUND_SCHEMA_TEMPLATE
            if stop_early
            else SELF_ASK_ROUND_SCHEMA_TEMPLATE
        )
        self._final_output = copy.deepcopy(SELF_ASK_FINAL_SCHEMA_TEMPLATE)

        # 4. Construct through BasicAgent.
        super().__init__(
            name=name,
            description=description,
            llm_engine=llm_engine,
            instructions=instructions,
            record_enabled=record_enabled,
            pre_invoke=pre_invoke,
            post_invoke=post_invoke,
            inputs_to_context=inputs_to_context,
            response_to_context=response_to_context,
            response_to_post=response_to_post,
            use_runtime_context=use_runtime_context,
            records_window=records_window,
            response_schema=response_schema,
        )

    # ------------------------------------------------------------------ #
    # Properties
    # ------------------------------------------------------------------ #
    @property
    def opening_question(self) -> AtomicInvokable:
        """The opening question invokable."""
        return self._opening_question

    @property
    def thinking_instructions(self) -> AtomicInvokable:
        """The thinking instructions invokable."""
        return self._thinking_instructions

    @property
    def thinking_rounds(self) -> int:
        """Number of Q/A pairs, or the cap under ``stop_early``. Mutable."""
        return self._thinking_rounds

    @thinking_rounds.setter
    def thinking_rounds(self, value: int) -> None:
        if type(value) is not int or value < 0:
            raise AgentError(
                f"{type(self).__name__}.thinking_rounds must be a concrete int "
                f">= 0, got {value!r}."
            )
        self._thinking_rounds = value

    @property
    def stop_early(self) -> bool:
        """Whether a null followup may end thinking before ``thinking_rounds``."""
        return self._stop_early

    # ------------------------------------------------------------------ #
    # Parameter sources
    # ------------------------------------------------------------------ #
    def _extra_parameter_sources(self) -> list[AtomicInvokable]:
        """``[instructions, thinking_instructions, opening_question]``: the earlier
        wins an overlap."""
        return [
            *super()._extra_parameter_sources(),
            self._thinking_instructions,
            self._opening_question,
        ]

    # ------------------------------------------------------------------ #
    # Strategy hooks
    # ------------------------------------------------------------------ #
    def _thinking_done(self, task: SelfAskTask) -> bool:
        """The round count is reached, or no question is pending."""
        return len(task.thoughts) >= self._thinking_rounds or not task.next_question

    def _generate_thoughts(self, task: SelfAskTask) -> None:
        """
        One question round.

        1. the question is ``task.next_question``; this is the last round when
           ``len(task.thoughts) == thinking_rounds - 1``
        2. render, call the engine with the final or the round schema, record the call
        3. ``_apply_reply``
        """
        question = task.next_question
        final = len(task.thoughts) == self._thinking_rounds - 1
        messages = self.render_task(task)
        engine_result = self._llm_engine.invoke({
            "messages": messages,
            "output_structure": self._final_output if final else self._round_output,
        })
        task.llm_records.append(LLMRecord(
            messages=list(task.task_messages),
            llm_result=engine_result,
        ))
        self._apply_reply(task, question, engine_result.result, final)

    async def _agenerate_thoughts(self, task: SelfAskTask) -> None:
        """Async twin of ``_generate_thoughts`` (awaits ``async_invoke``)."""
        question = task.next_question
        final = len(task.thoughts) == self._thinking_rounds - 1
        messages = self.render_task(task)
        engine_result = await self._llm_engine.async_invoke({
            "messages": messages,
            "output_structure": self._final_output if final else self._round_output,
        })
        task.llm_records.append(LLMRecord(
            messages=list(task.task_messages),
            llm_result=engine_result,
        ))
        self._apply_reply(task, question, engine_result.result, final)

    def _apply_reply(self, task: SelfAskTask, question: str, reply: Any, final: bool) -> None:
        """
        Validate one round's reply, then record it and set the next question.
        Validates before touching the task, so a bad reply leaves it unchanged.

        1. ``reply`` must be a ``Mapping`` with a ``str`` ``response``, else
           ``AgentInvocationError``; a blank response is kept
        2. last round: any ``followup`` is ignored, the next question is ``""``
        3. other rounds: ``followup`` is read; under ``stop_early`` ``None`` is
           ``""``; it must then be a ``str`` (``AgentInvocationError`` otherwise),
           stripped; without ``stop_early`` it must also be non-blank
           (``AgentInvocationError``); under ``stop_early`` blank ends thinking
        4. append ``QAThought(question, response.strip())``; set
           ``task.next_question`` to the followup (``""`` when thinking ends)
        """
        # 1. The answer.
        if not isinstance(reply, Mapping) or not isinstance(reply.get("response"), str):
            raise AgentInvocationError(
                f"{self.full_name}: a self-ask thinking reply must be an object with "
                f"a string 'response', got {reply!r}."
            )

        # 2-3. The next question.
        next_question = ""
        if not final:
            followup = reply.get("followup")
            if self._stop_early and followup is None:
                followup = ""
            if not isinstance(followup, str):
                raise AgentInvocationError(
                    f"{self.full_name}: a self-ask thinking reply's 'followup' must be "
                    f"a string or null, got {followup!r}."
                    if self._stop_early else
                    f"{self.full_name}: a self-ask thinking reply must carry a "
                    f"non-blank string 'followup' before the last round, got {followup!r}."
                )
            next_question = followup.strip()
            if not next_question and not self._stop_early:
                raise AgentInvocationError(
                    f"{self.full_name}: a self-ask thinking reply must carry a "
                    f"non-blank string 'followup' before the last round, got {followup!r}."
                )

        # 4. Record.
        task.thoughts.append(QAThought(question=question, answer=reply["response"].strip()))
        task.next_question = next_question

    def _render_thoughts(self, task: SelfAskTask) -> str:
        """The Q/A text between the thoughts markers."""
        return render_qa_thoughts(task.thoughts)

    def _render_thinking_directive(self, task: SelfAskTask) -> str:
        """
        The pending question under its label, last; a budget line above it when
        one applies.

        ``remaining = thinking_rounds - len(task.thoughts) - 1`` (questions after this
        one): ``<= 0`` gives ``SELF_ASK_LAST_QUESTION_LINE``; otherwise, under
        ``stop_early`` only, ``SELF_ASK_AT_MOST_REMAINING_LINE.format(remaining=...)``.
        Without ``stop_early`` a non-final round has no line. The question is
        concatenated after the label, never formatted.
        """
        question = QUESTION_LABEL + " " + task.next_question
        remaining = self._thinking_rounds - len(task.thoughts) - 1
        if remaining <= 0:
            return SELF_ASK_LAST_QUESTION_LINE + "\n" + question
        if self._stop_early:
            return SELF_ASK_AT_MOST_REMAINING_LINE.format(remaining=remaining) + "\n" + question
        return question

    # ------------------------------------------------------------------ #
    # Rendering
    # ------------------------------------------------------------------ #
    def _render_instructions(self, task: SelfAskTask) -> None:
        """
        1. ``super()._render_instructions(task)`` (the main instructions)
        2. ``thinking_rounds == 0``: return (thinking never runs)
        3. invoke the opening question once with only its own parameter names;
           ``check_text`` its result into ``task.next_question``
        4. invoke the thinking instructions once with only its own parameter
           names; a non-``str`` result raises ``TypeError``; store it in
           ``task.thinking_instructions``
        """
        super()._render_instructions(task)
        if self._thinking_rounds == 0:
            return
        opener = self._opening_question
        inputs = {
            p.name: task.agentic_inputs[p.name]
            for p in opener.parameters if p.name in task.agentic_inputs
        }
        task.next_question = check_text(
            opener.invoke(inputs).result,
            f"{self.full_name}: opening question ({opener.name!r}) result",
        )
        thinking_instructions = self._thinking_instructions
        inputs = {
            p.name: task.agentic_inputs[p.name]
            for p in thinking_instructions.parameters if p.name in task.agentic_inputs
        }
        text = thinking_instructions.invoke(inputs).result
        if not isinstance(text, str):
            raise TypeError(
                f"{self.full_name}: thinking instructions ({thinking_instructions.name!r}) returned "
                f"{type(text).__name__}; thinking instructions must render to a str."
            )
        task.thinking_instructions = text

    async def _async_render_instructions(self, task: SelfAskTask) -> None:
        """Async twin of ``_render_instructions`` (awaits ``async_invoke``)."""
        await super()._async_render_instructions(task)
        if self._thinking_rounds == 0:
            return
        opener = self._opening_question
        inputs = {
            p.name: task.agentic_inputs[p.name]
            for p in opener.parameters if p.name in task.agentic_inputs
        }
        task.next_question = check_text(
            (await opener.async_invoke(inputs)).result,
            f"{self.full_name}: opening question ({opener.name!r}) result",
        )
        thinking_instructions = self._thinking_instructions
        inputs = {
            p.name: task.agentic_inputs[p.name]
            for p in thinking_instructions.parameters if p.name in task.agentic_inputs
        }
        text = (await thinking_instructions.async_invoke(inputs)).result
        if not isinstance(text, str):
            raise TypeError(
                f"{self.full_name}: thinking instructions ({thinking_instructions.name!r}) returned "
                f"{type(text).__name__}; thinking instructions must render to a str."
            )
        task.thinking_instructions = text

    def _render_system_message(self, task: SelfAskTask) -> list[dict[str, str]]:
        """
        1. thinking finished: the inherited (instructions) message
        2. otherwise two sections joined by a blank line: ``SELF_ASK_PROMPT``
           (plus ``SELF_ASK_STOP_EARLY_SECTION`` under ``stop_early``, after a
           blank line) in a ``SELF-ASK INSTRUCTIONS`` frame; then
           ``THINKING_INSTRUCTIONS_PRECEDENCE``, a newline and the thinking
           instructions in their ``USER-DEFINED THINKING INSTRUCTIONS`` frame
        """
        if task.thinking_complete:
            return super()._render_system_message(task)
        fixed = SELF_ASK_PROMPT
        if self._stop_early:
            fixed += "\n\n" + SELF_ASK_STOP_EARLY_SECTION
        sections = [
            frame_content(fixed, "SELF-ASK INSTRUCTIONS"),
            THINKING_INSTRUCTIONS_PRECEDENCE
            + "\n"
            + frame_content(task.thinking_instructions, "USER-DEFINED THINKING INSTRUCTIONS"),
        ]
        return [{"role": "system", "content": "\n\n".join(sections)}]

    # ------------------------------------------------------------------ #
    # Serialization
    # ------------------------------------------------------------------ #
    def to_dict(self) -> dict:
        """Diagnostic snapshot including both slots and the two knobs."""
        d = super().to_dict()
        d["thinking_instructions"] = self._thinking_instructions.to_dict()
        d["opening_question"] = self._opening_question.to_dict()
        d["thinking_rounds"] = self._thinking_rounds
        d["stop_early"] = self._stop_early
        return d
