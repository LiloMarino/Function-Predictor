from __future__ import annotations

import sympy as sp

from . import X, FunctionDefinition

a, b, c, d = sp.symbols("a b c d")

LOGARITHMIC_FUNCTIONS = [
    FunctionDefinition(
        name="logarithmic",
        category="logarithmic",
        expression=a * sp.log(b * X + c) + d,
        parameter_names=("a", "b", "c", "d"),
        positive=b * X + c,
    )
]
