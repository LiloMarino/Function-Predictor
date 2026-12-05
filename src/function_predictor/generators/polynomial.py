from __future__ import annotations

import sympy as sp

from . import X, FunctionDefinition

a, b, c, d, e = sp.symbols("a b c d e")

POLYNOMIAL_FUNCTIONS = [
    FunctionDefinition(
        name="linear",
        category="polynomial",
        expression=a * X + b,
        parameter_names=("a", "b"),
    ),
    FunctionDefinition(
        name="quadratic",
        category="polynomial",
        expression=a * X**2 + b * X + c,
        parameter_names=("a", "b", "c"),
    ),
    FunctionDefinition(
        name="cubic",
        category="polynomial",
        expression=a * X**3 + b * X**2 + c * X + d,
        parameter_names=("a", "b", "c", "d"),
    ),
    FunctionDefinition(
        name="quartic",
        category="polynomial",
        expression=a * X**4 + b * X**3 + c * X**2 + d * X + e,
        parameter_names=("a", "b", "c", "d", "e"),
    ),
]
