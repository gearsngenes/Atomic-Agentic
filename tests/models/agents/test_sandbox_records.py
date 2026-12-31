"""Records of the sandbox: ``ImportClause`` and ``TypeAccess``."""

from __future__ import annotations

from collections import Counter

import pytest

from atomic_agentic.models.agents.sandbox import ImportClause, TypeAccess


class TestImportClause:
    @pytest.mark.parametrize(
        "clause, bound, statement",
        [
            (ImportClause("math"), ("math",), "import math"),
            (ImportClause("numpy", module_alias="np"), ("np",), "import numpy as np"),
            (ImportClause("a.b", module_alias="ab"), ("ab",), "import a.b as ab"),
            (ImportClause("datetime", names=("date",)), ("date",), "from datetime import date"),
            (ImportClause("datetime", names=(("date", "d"),)), ("d",), "from datetime import date as d"),
            (
                ImportClause("x.y", names=(("a", "z"), "b", ("c", "d"))),
                ("z", "b", "d"),
                "from x.y import a as z, b, c as d",
            ),
        ],
    )
    def test_the_bound_names_and_the_statement(self, clause: ImportClause, bound: tuple, statement: str) -> None:
        assert (clause.bound_names, clause.statement) == (bound, statement)

    def test_a_module_form_binds_the_module_name_and_a_from_form_binds_no_module(self) -> None:
        assert ImportClause("math").module_alias == "math" and ImportClause("math").names == ()
        from_form = ImportClause("datetime", names=("date",))
        assert from_form.module_alias is None and from_form.names == (("date", None),)

    @pytest.mark.parametrize(
        "args, kwargs, error, message",
        [
            (("a.b",), {}, ValueError, "binds 'a'"),
            (("x", ("*",)), {}, ValueError, "star imports"),
            (("1x",), {}, ValueError, "not a module path"),
            (("a..b",), {}, ValueError, "not a module path"),
            (("x", ("class",)), {}, ValueError, "not a name"),
            (("x", (("y", "not an id"),)), {}, ValueError, "not a name"),
            (("x",), {"module_alias": "not an id"}, ValueError, "not a name"),
            (("x", ("y",)), {"module_alias": "z"}, ValueError, "names and module_alias"),
            (("x", ("y", ("z", "y"))), {}, ValueError, "bound twice"),
            ((3,), {}, TypeError, "module must be a str"),
            (("x", (3,)), {}, TypeError, "pair"),
            (("x", ((3, "a"),)), {}, TypeError, "target must be a str"),
            (("x", (("a", 3),)), {}, TypeError, "alias must be a str"),
            (("x", "abc"), {}, TypeError, "iterable of names"),
            (("x",), {"module_alias": 3}, TypeError, "module_alias must be a str"),
        ],
    )
    def test_a_bad_clause_raises(self, args: tuple, kwargs: dict, error: type, message: str) -> None:
        with pytest.raises(error, match=message):
            ImportClause(*args, **kwargs)

    def test_names_are_nfkc_normalized(self) -> None:
        assert ImportClause("x", names=("\ufb01le",)).names == (("file", None),)
        assert ImportClause("x", module_alias="\ufb01le").module_alias == "file"

    def test_equality_and_hash_ignore_the_resolved_values(self) -> None:
        bare = ImportClause("x", names=("y",))
        resolved = bare.with_values({"y": 1})

        assert resolved == bare and hash(resolved) == hash(bare)
        assert ImportClause("x", names=("y",)) != ImportClause("x", names=(("y", "z"),))
        assert ImportClause("x", names=("y",)) == ImportClause("x", names=(("y", None),))

    def test_with_values_returns_a_read_only_copy_and_leaves_the_original(self) -> None:
        bare = ImportClause("x", names=("y",))
        source = {"y": 1}
        resolved = bare.with_values(source)
        source["y"] = 2

        assert bare.values is None and resolved.values == {"y": 1}
        with pytest.raises(TypeError):
            resolved.values["y"] = 3  # type: ignore[index]

    def test_classes_are_the_distinct_non_builtin_classes_among_the_values(self) -> None:
        clause = ImportClause("m", names=("a", "b", "c", "d", "e")).with_values(
            {"a": Counter, "b": Counter, "c": len, "d": int, "e": 3}
        )

        assert clause.classes == (Counter,)

    def test_a_module_forms_classes_come_from_its_bucket(self) -> None:
        assert ImportClause("m").with_values({"Counter": Counter, "f": len}).classes == (Counter,)

    def test_the_declaration_is_frozen(self) -> None:
        with pytest.raises(AttributeError):
            ImportClause("x").module = "y"  # type: ignore[misc]


class TestTypeAccess:
    def test_an_accept_list_allows_only_its_names(self) -> None:
        access = TypeAccess(accept=frozenset({"a"}))

        assert "a" in access and "b" not in access and access.mode == "accept"

    def test_a_reject_list_allows_every_public_name_but_the_rejected(self) -> None:
        reject = TypeAccess(reject=frozenset({"a"}))

        assert "b" in reject and "a" not in reject and reject.mode == "reject"

    @pytest.mark.parametrize("access", [TypeAccess(reject=frozenset()), TypeAccess(accept=frozenset({"_x"}))])
    def test_an_underscore_name_is_never_allowed(self, access: TypeAccess) -> None:
        assert "_x" not in access and "__class__" not in access

    def test_a_non_string_is_not_contained(self) -> None:
        assert 3 not in TypeAccess(reject=frozenset())

    def test_both_lists_or_a_bad_type_raises(self) -> None:
        with pytest.raises(ValueError, match="not both"):
            TypeAccess(accept=frozenset(), reject=frozenset())
        with pytest.raises(TypeError):
            TypeAccess(accept=["a"])  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            TypeAccess(reject=frozenset(), known={"a"})  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="give an accept list"):
            TypeAccess()
