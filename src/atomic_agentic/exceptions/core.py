class ScriptTimeoutError(BaseException):
    """A CodeAct script ran past its time limit. A ``BaseException`` so the
    script's ``except Exception`` cannot catch it."""


class ScriptContainmentError(RuntimeError):
    """A CodeAct script ended holding an instance of a class it wrote, where the
    sandbox's ``instance_level`` does not let one leave the run. An ordinary
    ``Exception``: it is the failed attempt's error, so the model sees the
    message and rewrites."""


class LLMCallBudgetError(RuntimeError):
    """A run used up the extra LLM calls it was allowed (a regeneration,
    replanning or rewrite budget).

    A runtime outcome, not a fault in the code. Catch this to catch all three
    budget errors; raise one of the subclasses, not this class. ``limit`` is
    the budget that was spent; any feedback text belongs in the message.
    """

    def __init__(self, message: str, *, limit: int) -> None:
        super().__init__(message)
        self.limit = limit


class RegenerationBudgetError(LLMCallBudgetError):
    """The ToolAgent family rejected drafts until ``regeneration_limit`` was spent."""


class ReplanningBudgetError(LLMCallBudgetError):
    """PlanActAgent spent a budget: ``replanning_limit`` (repair rounds) or ``statements_limit``
    (statements); ``limit`` is the one that ran out."""


class RewriteBudgetError(LLMCallBudgetError):
    """CodeActAgent's ``rewrite_limit`` was spent."""


class TraversalLimitError(RuntimeError):
    """A Graph run reached ``max_traversal_depth`` with nodes still ready.

    ``limit`` is the depth cap; ``pending`` holds the names of the nodes that
    were still ready. Counts node visits, not LLM calls, so it sits outside
    the budget family.
    """

    def __init__(self, message: str, *, limit: int, pending: tuple[str, ...]) -> None:
        super().__init__(message)
        self.limit = limit
        self.pending = pending


__all__ = [
    "ScriptTimeoutError",
    "ScriptContainmentError",
    "LLMCallBudgetError",
    "RegenerationBudgetError",
    "ReplanningBudgetError",
    "RewriteBudgetError",
    "TraversalLimitError",
]
