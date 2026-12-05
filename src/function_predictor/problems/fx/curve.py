"""A curva do problema f(x): uma instância fixa de cada função, os pontos e a normalização.

Cada função do gerador tem uma instância só, com os parâmetros sorteados nas faixas
de `DEFAULT_PARAM_RANGES` por uma semente que depende apenas do nome da função: a
mesma função dá sempre os mesmos parâmetros, em qualquer máquina.

O modelo vê x e y normalizados pela média e pelo desvio-padrão dos pontos de
treino. Os pontos de "dentro" e de "fora" usam essa mesma média e esse mesmo desvio,
então o erro de qualquer conjunto é medido na mesma régua: desvios-padrão do y de treino.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import sympy as sp

from function_predictor.datasets import ALL_FUNCTIONS, DEFAULT_PARAM_RANGES, generate_random_functions
from function_predictor.generators import FunctionInstance
from function_predictor.problem import DataSet

FUNCTION_NAMES = tuple(definition.name for definition in ALL_FUNCTIONS)

PARAMS_SEED = 2024

TRAIN_START = 0.0
TRAIN_END = 40.0
N_TRAIN = 200
OUTSIDE_END = 60.0
N_OUTSIDE = 100

TRAIN_X = np.linspace(TRAIN_START, TRAIN_END, N_TRAIN)
# O ponto do meio de cada par de pontos de treino vizinhos: dentro do intervalo, nunca visto no treino.
INSIDE_X = (TRAIN_X[:-1] + TRAIN_X[1:]) / 2
# Continua o treino na mesma densidade, sem repetir o último ponto de treino.
OUTSIDE_X = np.linspace(TRAIN_END, OUTSIDE_END, N_OUTSIDE + 1)[1:]


@dataclass(frozen=True, slots=True)
class Normalization:
    """Média e desvio-padrão de x e de y nos pontos de treino."""

    x_mean: float
    x_std: float
    y_mean: float
    y_std: float

    def normalize_x(self, x: np.ndarray) -> np.ndarray:
        return (x - self.x_mean) / self.x_std

    def normalize_y(self, y: np.ndarray) -> np.ndarray:
        return (y - self.y_mean) / self.y_std

    def denormalize_y(self, y: np.ndarray) -> np.ndarray:
        """Volta o y normalizado para a escala real."""
        return y * self.y_std + self.y_mean

    def denormalize_formula(self, formula: sp.Expr, variable: sp.Symbol, x: sp.Symbol) -> sp.Expr:
        """A fórmula do espaço normalizado, escrita na escala real de x e de y.

        Em `formula`, `variable` é o x normalizado: x' = (x − média)/desvio. O y' que
        ela dá volta para a escala real por y = y'·desvio + média. O resultado está em
        `x` e simplificado.
        """
        return sp.simplify(
            formula.subs(variable, (x - self.x_mean) / self.x_std) * self.y_std + self.y_mean
        )


def build_function(name: str) -> FunctionInstance:
    """A instância fixa da função `name`."""
    definition = next(d for d in ALL_FUNCTIONS if d.name == name)
    rng = np.random.default_rng([PARAMS_SEED, *name.encode()])
    return generate_random_functions(
        [definition], {name: DEFAULT_PARAM_RANGES[name]}, 1, rng
    )[0]


def normalization_of(function: FunctionInstance) -> Normalization:
    y = function.generator(TRAIN_X)
    return Normalization(
        x_mean=float(np.mean(TRAIN_X)),
        x_std=float(np.std(TRAIN_X)),
        y_mean=float(np.mean(y)),
        y_std=float(np.std(y)),
    )


def build_data_set(function: FunctionInstance, normalization: Normalization, x: np.ndarray) -> DataSet:
    """Os pontos `x` da função, normalizados; cada ponto é o próprio grupo."""
    return DataSet(
        inputs=normalization.normalize_x(x).reshape(-1, 1),
        targets=normalization.normalize_y(function.generator(x)),
        groups=np.arange(len(x)),
    )
