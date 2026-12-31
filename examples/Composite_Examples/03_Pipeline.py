"""
03_Pipeline.py

Pipeline: a fixed chain of steps with plain functions (no LLM, no keys).

Demonstrates:
- a bare chain: each non-last step returns a dict that merges into shared state
- state_maps={step_index: map}: store, filter or rename a step's response; the
  last step takes none, its raw response is the result (a final callable reshapes it)
- the optional parameters= override for an input only a later step declares
- a Pipeline used as a step of another Pipeline, and to_config()

Run from the repo root:
    python examples/Composite_Examples/03_Pipeline.py
"""

from __future__ import annotations

from typing import Any

from atomic_agentic.composites import Pipeline
from atomic_agentic.models.parameters import Param


# ---------------------------------------------------------------------
# Step functions
# ---------------------------------------------------------------------
def add_and_carry(a: int, b: int) -> dict[str, int]:
    return {"total": a + b, "carried": a}


def multiply(total: int, carried: int) -> dict[str, int]:
    return {"product": total * carried}


def to_message(product: int) -> str:
    return f"The product is {product}"


def stats(product: int) -> dict[str, Any]:
    return {"is_even": product % 2 == 0, "digits": len(str(product)), "extra": "unused"}


def only_even_and_size(is_even: bool, digits: int) -> dict[str, Any]:
    return {"even": is_even, "size": digits}


def double_total(total: int) -> int:
    return total * 2


def describe_amount(amount: int) -> str:
    return f"amount={amount}"


def shout(message: str) -> str:
    return message.upper()


def scale(value: int) -> dict[str, int]:
    return {"scaled": value * 10}


def tag(scaled: int, prefix: str = "item") -> str:
    return f"{prefix}-{scaled}"


def bare_chain_demo() -> None:
    print("\n=== 1. Bare chain ===")
    pipe = Pipeline("bare_chain", "Add, multiply, then phrase.", [add_and_carry, multiply, to_message])
    result = pipe.invoke({"a": 2, "b": 5})
    print("result    :", result.result)
    print("invoker_id:", result.invoker_id)
    print("type      :", type(result).__name__, "(no trace)")
    print("return_type:", pipe.return_type)


def state_map_demo() -> None:
    print("\n=== 2. State maps ===")
    demos = {
        # list: keep only these keys of step 0's response
        "list": (
            Pipeline(
                "keep_total", "Keep the total only.", [add_and_carry, double_total],
                state_maps={0: ["total"]},
            ),
            {"a": 2, "b": 5},
        ),
        # dict: rename a key (selector -> destination)
        "dict": (
            Pipeline(
                "rename_total", "Rename total to amount.", [add_and_carry, describe_amount],
                state_maps={0: {"total": "amount"}},
            ),
            {"a": 2, "b": 5},
        ),
        # str: store a non-mapping response under one key
        "str": (
            Pipeline(
                "store_message", "Store the message.", [to_message, shout],
                state_maps={0: "message"},
            ),
            {"product": 7},
        ),
    }
    for label, (pipe, inputs) in demos.items():
        print(f"{label:5}: {pipe.invoke(inputs).result!r:22} return_type={pipe.return_type}")

    print("\nThe last step takes no state map; a final callable reshapes the result:")
    reshaped = Pipeline(
        "reshaped", "Shape the stats.", [add_and_carry, multiply, stats, only_even_and_size]
    )
    print("reshaped:", reshaped.invoke({"a": 2, "b": 5}).result)


def parameters_demo() -> None:
    print("\n=== 3. parameters= override ===")
    steps = [scale, tag]
    plain = Pipeline("tagger", "Scale then tag.", steps)
    print("declared inputs  :", [p.name for p in plain.parameters])
    print("without override :", plain.invoke({"value": 3, "prefix": "box"}).result)

    # step 0 declares only "value"; declaring "prefix" lets it reach the later step
    declared = [
        Param(name="value", index=0, kind=Param.KEYWORD_ONLY, type=("int",)),
        Param(name="prefix", index=1, kind=Param.KEYWORD_ONLY, type=("str",)),
    ]
    forwarded = Pipeline("tagger_with_prefix", "Scale then tag.", steps, parameters=declared)
    print("declared inputs  :", [p.name for p in forwarded.parameters])
    print("with override    :", forwarded.invoke({"value": 3, "prefix": "box"}).result)


def nesting_demo() -> None:
    print("\n=== 4. A Pipeline as a step ===")
    inner = Pipeline("inner", "Add, multiply, phrase.", [add_and_carry, multiply, to_message])
    outer = Pipeline(
        "outer",
        "Run the inner pipeline, then shout the message.",
        [inner, shout],
        state_maps={0: "message"},
    )
    print("result:", outer.invoke({"a": 3, "b": 4}).result)
    data = outer.to_config()
    print("to_config keys:", sorted(data))
    print("outer steps  :", [data["components"][step["ref"]]["name"] for step in data["steps"]])
    print("state_maps   :", data["state_maps"])


def main() -> None:
    bare_chain_demo()
    state_map_demo()
    parameters_demo()
    nesting_demo()


if __name__ == "__main__":
    main()
