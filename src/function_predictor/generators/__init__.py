"""As funções do gerador: cada uma é uma expressão SymPy, e o numpy sai dela.

A expressão é a única definição da função. O gerador numpy vem de `sympy.lambdify`,
e a fórmula de uma instância é a mesma expressão com os parâmetros sorteados.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import sympy as sp

# O símbolo da variável de todas as funções.
X = sp.Symbol("x")


class Generator(Protocol):
    def __call__(self, x: np.ndarray | float) -> np.ndarray: ...


@dataclass(frozen=True, slots=True)
class FunctionDefinition:
    """Uma função com parâmetros simbólicos.

    `expression` usa `X` e um símbolo por nome de `parameter_names`. Quando
    `positive` existe, a função só vale onde essa expressão é maior que zero (o
    argumento do logaritmo); fora disso o gerador levanta ValueError.
    A ordem dos termos e das operações da expressão é a ordem em que o numpy as
    calcula: o gerador reproduz bit a bit o valor escrito à mão.
    """

    name: str
    category: str
    expression: sp.Expr
    parameter_names: tuple[str, ...]
    positive: sp.Expr | None = None
    _compiled: Callable[..., np.ndarray] = field(init=False, repr=False)
    _compiled_positive: Callable[..., np.ndarray] | None = field(init=False, repr=False)

    def __post_init__(self) -> None:
        arguments = (X, *(sp.Symbol(name) for name in self.parameter_names))
        object.__setattr__(self, "_compiled", sp.lambdify(arguments, self.expression, "numpy"))
        object.__setattr__(
            self,
            "_compiled_positive",
            None if self.positive is None else sp.lambdify(arguments, self.positive, "numpy"),
        )

    def generator(self, params: Mapping[str, float]) -> Generator:
        """A função numpy com os parâmetros `params` fixos."""
        values = [float(params[name]) for name in self.parameter_names]

        def f(x: np.ndarray | float) -> np.ndarray:
            x_values = np.asarray(x, dtype=float)
            if self._compiled_positive is not None and np.any(self._compiled_positive(x_values, *values) <= 0):
                raise ValueError(f"{self.name} domain error: {self.positive} must be > 0")
            return self._compiled(x_values, *values)

        return f

    def formula(self, params: Mapping[str, float]) -> sp.Expr:
        """A expressão com os parâmetros `params` no lugar dos símbolos."""
        return self.expression.subs({sp.Symbol(name): float(params[name]) for name in self.parameter_names})


@dataclass(frozen=True, slots=True)
class FunctionInstance:
    name: str
    category: str
    generator: Generator
    formula: sp.Expr
    params: dict[str, float]

