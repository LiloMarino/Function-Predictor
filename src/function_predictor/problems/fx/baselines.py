"""A régua do problema f(x): o polinômio de grau 4 de melhor ajuste nos pontos de treino."""

from __future__ import annotations

import numpy as np

from function_predictor.model import FormulaModel
from function_predictor.problem import DataSet

DEGREE = 4


def polynomial_fit(train_set: DataSet) -> FormulaModel:
    """Mínimos quadrados nos pontos de treino normalizados.

    É exato nos polinômios de grau até 4 e não tem chance nas senoides fora do intervalo.
    """
    coefficients = np.polyfit(train_set.inputs[:, 0], train_set.targets, DEGREE)
    return FormulaModel(lambda inputs: np.polyval(coefficients, inputs[:, 0]))
