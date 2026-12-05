from __future__ import annotations

import sympy as sp

from . import X, FunctionDefinition

a, b, c = sp.symbols("a b c")

EXPONENTIAL_FUNCTIONS = [
    FunctionDefinition(
        name="exponential",
        category="exponential",
        expression=a * sp.exp(b * X) + c,
        parameter_names=("a", "b", "c"),
    )
]
