from __future__ import annotations

import sympy as sp

from . import X, FunctionDefinition

a, b, c, d = sp.symbols("a b c d")

TRIGONOMETRIC_FUNCTIONS = [
    FunctionDefinition(
        name="sine",
        category="trigonometric",
        expression=a * sp.sin(b * X + c) + d,
        parameter_names=("a", "b", "c", "d"),
    ),
    FunctionDefinition(
        name="cosine",
        category="trigonometric",
        expression=a * sp.cos(b * X + c) + d,
        parameter_names=("a", "b", "c", "d"),
    ),
]
