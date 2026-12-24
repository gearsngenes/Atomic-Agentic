"""Records of the sandbox: ``ImportClause``, ``BoundImport`` and ``TypeAccess``."""

from __future__ import annotations

import pytest

from atomic_agentic.models.agents.sandbox import BoundImport, ImportClause, TypeAccess


class TestImportClause:
    @pytest.mark.parametrize(
        "clause, bound, statement",
        [
            (ImportClause("math"), "math", "import math"),
            (ImportClause("numpy", alias="np"), "np", "import numpy as np"),
            (ImportClause("a.b", alias="ab"), "ab", "import a.b as ab"),
            (ImportClause("datetime", "date"), "date", "from datetime import date"),
            (ImportClause("datetime", "date", "d"), "d", "from datetime import date as d"),
        ],
    )
    def test_the_bound_name_and_the_statement(self, clause: ImportClause, bound: str, statement: str) -> None:
        assert (clause.bound, clause.statement) == (bound, statement)

    @pytest.mark.parametrize(
        "args, error, message",
        [
            (("a.b",), ValueError, "binds 'a'"),
            (("x", "*"), ValueError, "star imports"),
            (("1x",), ValueError, "not a module path"),
            (("a..b",), ValueError, "not a module path"),
            (("x", "class"), ValueError, "not a name"),
            (("x", None, "not an id"), ValueError, "not a name"),
            ((3,), TypeError, "module must be a str"),
            (("x", 3), TypeError, "target must be a str"),
        ],
    )
    def test_a_bad_clause_raises(self, args: tuple, error: type, message: str) -> None:
        with pytest.raises(error, match=message):
            ImportClause(*args)

    def test_names_are_nfkc_normalized_and_equal_clauses_compare_equal(self) -> None:
        assert ImportClause("x", "\ufb01le").target == "file"
        assert ImportClause("x", "y") == ImportClause("x", "y", None)


class TestTypeAccess:
    def test_an_accept_list_allows_only_its_names(self) -> None:
        access = TypeAccess(accept=frozenset({"a"}))

        assert "a" in access and "b" not in access and access.mode == "accept"

    def test_a_reject_list_and_no_list_allow_every_public_name_but_the_rejected(self) -> None:
        reject = TypeAccess(reject=frozenset({"a"}))
        every = TypeAccess()

        assert "b" in reject and "a" not in reject and reject.mode == "reject"
        assert "a" in every and every.mode == "all"

    @pytest.mark.parametrize("access", [TypeAccess(), TypeAccess(reject=frozenset()), TypeAccess(accept=frozenset({"_x"}))])
    def test_an_underscore_name_is_never_allowed(self, access: TypeAccess) -> None:
        assert "_x" not in access and "__class__" not in access

    def test_a_non_string_is_not_contained(self) -> None:
        assert 3 not in TypeAccess()

    def test_both_lists_or_a_bad_type_raises(self) -> None:
        with pytest.raises(ValueError, match="not both"):
            TypeAccess(accept=frozenset(), reject=frozenset())
        with pytest.raises(TypeError):
            TypeAccess(accept=["a"])  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            TypeAccess(known={"a"})  # type: ignore[arg-type]


def test_bound_import_holds_its_parts() -> None:
    clause = ImportClause("math")
    bound = BoundImport(clause, 1, frozenset({"pi"}))

    assert (bound.clause, bound.value, bound.names) == (clause, 1, frozenset({"pi"}))
