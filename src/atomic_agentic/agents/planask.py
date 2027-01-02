"""
PlanAskAgent: ask a fixed list of questions, then reply.

The questions are fixed before thinking starts, by a list or by a supplier
invokable called once per invoke. Each question is one thinking round with a
free-text answer; the answers are the THOUGHTS the reply reads.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any, Callable, Mapping, Optional

from .thinking import ThinkingAgent
from ..constants.prompts import (
    DEFAULT_ASK_THINKING_INSTRUCTIONS,
    DEFAULT_INSTRUCTIONS,
    DEFAULT_PRE_INVOKE,
    PLAN_ASK_PROMPT,
    QUESTION_LABEL,
)
from ..invokables.atomic_invokable import AtomicInvokable
from ..llm.base import LLMEngine
from ..models.agents.records import LLMRecord
from ..models.agents.tasks import PlanAskTask
from ..models.agents.thoughts import QAThought
from ..utils.core import check_text_list
from ..utils.rendering import frame_content, render_qa_thoughts


class PlanAskAgent(ThinkingAgent):
    """
    Ask a fixed list of questions, one thinking round each, then reply.

    Phases: plan (the supplier is called once, as the last step of
    ``pre_process``, and its list becomes ``task.questions``), ask (one engine
    call per question, each answer a ``QAThought``), reply (as a ``BasicAgent``
    would, reading the Q/A pairs as THOUGHTS). An empty plan skips thinking.
    The questions are fixed once resolved: later answers shape later answers
    (they are in context) but never later questions.

    ``questions_supplier`` is a fixed list of question strings, kept as a tuple,
    or an invokable returning such a list. ``thinking_instructions`` is the user's part of the thinking
    system message, as on ``ScratchpadAgent``: it follows the fixed
    ``PLAN_ASK_PROMPT`` (itself in a ``PLAN-ASK INSTRUCTIONS`` frame), in a
    ``USER-DEFINED THINKING INSTRUCTIONS`` frame, and is
    skipped when the plan is empty. Each question is the last message while
    thinking, as ``QUESTION: <question>``. The thinker does not see
    ``instructions``. Answers are stripped and otherwise kept as written.

    ``instructions``, ``thinking_instructions`` and an invokable
    ``questions_supplier`` are each rendered or called once per invoke, and their
    parameters join the agent's signature in that priority order; the base reconciliation applies (a
    compatible overlap merges with a warning, a collision raises). All three are
    read-only: to vary the questions between runs, pass a callable that reads the
    caller's own state.
    """

    _TASK_CLS = PlanAskTask

    def __init__(
        self,
        name: str,
        description: str,
        llm_engine: LLMEngine,
        questions_supplier: Sequence[str] | Callable[..., Any] | AtomicInvokable,
        instructions: str | Callable[..., Any] | AtomicInvokable = DEFAULT_INSTRUCTIONS,
        thinking_instructions: str | Callable[..., Any] | AtomicInvokable = DEFAULT_ASK_THINKING_INSTRUCTIONS,
        pre_invoke: str | Callable[..., Any] | AtomicInvokable = DEFAULT_PRE_INVOKE,
        post_invoke: Optional[str | Callable[..., Any] | AtomicInvokable] = None,
        context_map: Iterable[str] | Mapping[Any, str] | None = None,
        response_to_post: str | Iterable[str] | Mapping[Any, str] = (),
        record_enabled: bool = True,
        records_window: Optional[int] = None,
        read_summaries: bool = True,
        summary_instructions: str | Callable[..., Any] | AtomicInvokable | None = None,
        *,
        response_schema: dict[str, Any] | None = None,
        hide_defaults: bool = False,
    ) -> None:
        """
        Parameters
        ----------
        questions_supplier : list | tuple | Callable | AtomicInvokable
            Required. A non-empty list or tuple of non-blank question strings
            (stored stripped), or a callable or invokable returning such a list
            (its return is checked each invoke). A bare ``str``
            raises ``TypeError``. Its parameters become agent inputs.
        thinking_instructions : str | Callable | AtomicInvokable
            As on ``ScratchpadAgent``; defaults to
            ``DEFAULT_ASK_THINKING_INSTRUCTIONS``.

        1. a list or tuple: check it, raise ``ValueError`` if empty, and keep it
           as a tuple; anything else goes through ``_slot``.
        2. coerce the thinking instructions through ``_slot``; both are set
           before ``super().__init__`` because ``_extra_parameter_sources``,
           called inside it, reads them.
        3. ``super().__init__`` forwards the rest (``BasicAgent`` builds the
           instructions).
        """
        # 1. A fixed list is data; anything else is a supplier slot.
        self._questions_supplier: tuple[str, ...] | AtomicInvokable
        if isinstance(questions_supplier, str):
            raise TypeError(
                f"{type(self).__name__}.questions_supplier must be a list, a tuple, "
                "a callable or an invokable, not a str."
            )
        if isinstance(questions_supplier, (list, tuple)):
            questions = check_text_list(
                questions_supplier, f"{type(self).__name__}.questions_supplier"
            )
            if not questions:
                raise ValueError(
                    f"{type(self).__name__}.questions_supplier must hold at least one question."
                )
            self._questions_supplier = questions
        else:
            self._questions_supplier = self._slot(
                questions_supplier,
                f"{name}_questions_supplier",
                f"Questions supplier of agent {name}",
            )

        # 2. The thinking instructions, read with it by the parameter-source hook.
        self._thinking_instructions = self._slot(
            thinking_instructions,
            f"{name}_thinking_instructions",
            f"Thinking instructions of agent {name}",
        )

        # 3. Construct through BasicAgent.
        super().__init__(
            hide_defaults=hide_defaults,
            name=name,
            description=description,
            llm_engine=llm_engine,
            instructions=instructions,
            record_enabled=record_enabled,
            pre_invoke=pre_invoke,
            post_invoke=post_invoke,
            context_map=context_map,
            response_to_post=response_to_post,
            records_window=records_window,
            read_summaries=read_summaries,
            summary_instructions=summary_instructions,
            response_schema=response_schema,
        )

    # ------------------------------------------------------------------ #
    # Properties (read-only)
    # ------------------------------------------------------------------ #
    @property
    def questions_supplier(self) -> tuple[str, ...] | AtomicInvokable:
        """The fixed questions, or the invokable that supplies them."""
        return self._questions_supplier

    # ------------------------------------------------------------------ #
    # Parameter sources
    # ------------------------------------------------------------------ #
    def _extra_parameter_sources(self) -> list[AtomicInvokable]:
        """``[instructions, thinking_instructions]``, plus an invokable ``questions_supplier``;
        the earlier wins an overlap."""
        sources = super()._extra_parameter_sources()
        if isinstance(self._questions_supplier, tuple):
            return sources
        return [*sources, self._questions_supplier]

    # ------------------------------------------------------------------ #
    # Strategy hooks
    # ------------------------------------------------------------------ #
    def _thinking_done(self, task: PlanAskTask) -> bool:
        """Every question is answered (an empty plan is done at once)."""
        return len(task.thoughts) >= len(task.questions)

    def _generate_thoughts(self, task: PlanAskTask) -> None:
        """
        One question round.

        1. the question is ``task.questions[len(task.thoughts)]``
        2. render, call the engine (free text), record the call
        3. append ``QAThought(question, answer.strip())``
        """
        question = task.questions[len(task.thoughts)]
        messages = self.render_task(task)
        engine_result = self._llm_engine.invoke({
            "messages": messages,
            "output_structure": None,
        })
        task.llm_records.append(LLMRecord(
            messages=list(task.task_messages),
            llm_result=engine_result,
        ))
        task.thoughts.append(QAThought(question=question, answer=engine_result.result.strip()))

    async def _agenerate_thoughts(self, task: PlanAskTask) -> None:
        """Async twin of ``_generate_thoughts`` (awaits ``async_invoke``)."""
        question = task.questions[len(task.thoughts)]
        messages = self.render_task(task)
        engine_result = await self._llm_engine.async_invoke({
            "messages": messages,
            "output_structure": None,
        })
        task.llm_records.append(LLMRecord(
            messages=list(task.task_messages),
            llm_result=engine_result,
        ))
        task.thoughts.append(QAThought(question=question, answer=engine_result.result.strip()))

    def _render_thoughts(self, task: PlanAskTask) -> str:
        """The Q/A text between the thoughts markers."""
        return render_qa_thoughts(task.thoughts)

    def _render_thinking_directive(self, task: PlanAskTask) -> str:
        """The pending question under its label."""
        return QUESTION_LABEL + " " + task.questions[len(task.thoughts)]

    # ------------------------------------------------------------------ #
    # Rendering
    # ------------------------------------------------------------------ #
    def _render_slots(self, task: PlanAskTask) -> None:
        """The plan step.

        1. ``super()._render_slots(task)`` (the main instructions).
        2. A fixed tuple is ``task.questions``. Otherwise invoke the supplier
           once over ``task.inputs``, check the result with
           ``check_text_list`` and store the tuple.
        3. No questions: return (thinking never runs).
        4. Invoke the thinking instructions once over ``task.inputs``;
           a non-``str`` result raises ``TypeError``; store the text in
           ``task.thinking_instructions``.
        """
        super()._render_slots(task)
        supplier = self._questions_supplier
        if isinstance(supplier, tuple):
            task.questions = supplier
        else:
            task.questions = check_text_list(
                supplier.invoke(task.inputs).result,
                f"{self.full_name}: questions supplier ({supplier.name!r}) result",
            )
        if not task.questions:
            return
        self._render_thinking_instructions(task)

    async def _async_render_slots(self, task: PlanAskTask) -> None:
        """Async twin of ``_render_slots`` (awaits ``async_invoke``)."""
        await super()._async_render_slots(task)
        supplier = self._questions_supplier
        if isinstance(supplier, tuple):
            task.questions = supplier
        else:
            task.questions = check_text_list(
                (await supplier.async_invoke(task.inputs)).result,
                f"{self.full_name}: questions supplier ({supplier.name!r}) result",
            )
        if not task.questions:
            return
        await self._async_render_thinking_instructions(task)

    def _render_system_message(self, task: PlanAskTask) -> list[dict[str, str]]:
        """
        1. thinking finished: the inherited (instructions) message
        2. otherwise ``PLAN_ASK_PROMPT`` in a ``PLAN-ASK INSTRUCTIONS`` frame, a
           blank line, then the thinking instructions in their
           ``USER-DEFINED THINKING INSTRUCTIONS`` frame
        """
        if task.thinking_complete:
            return super()._render_system_message(task)
        content = (
            frame_content(PLAN_ASK_PROMPT, "PLAN-ASK INSTRUCTIONS")
            + "\n\n"
            + frame_content(task.thinking_instructions, "USER-DEFINED THINKING INSTRUCTIONS")
        )
        return [{"role": "system", "content": content}]

    # ------------------------------------------------------------------ #
    # Serialization
    # ------------------------------------------------------------------ #
    def _to_entry(self, ref: Callable[[Any], dict[str, str]]) -> dict[str, Any]:
        """The ``ThinkingAgent`` entry plus ``questions_supplier``: the fixed list, or a ref."""
        d = super()._to_entry(ref)
        supplier = self.questions_supplier
        d["questions_supplier"] = list(supplier) if isinstance(supplier, tuple) else ref(supplier)
        return d
