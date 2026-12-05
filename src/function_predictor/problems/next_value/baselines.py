"""Modelos de referência para comparar com os métodos treinados.

Todos recebem as janelas normalizadas (uma por linha) e devolvem a previsão na
mesma escala, o contrato de `function_predictor.model.Model`. Os três são somas
ponderadas da janela com pesos que somam 1, e por isso dão a mesma resposta com
ou sem normalização.
"""

from __future__ import annotations

import numpy as np

from function_predictor.model import FormulaModel, Model

# Coeficientes da recorrência Δ⁵y = 0, aplicados do valor mais antigo ao mais recente:
# y[n+1] = y[n-4] - 5·y[n-3] + 10·y[n-2] - 10·y[n-1] + 5·y[n].
# Ela é exata para qualquer polinômio de grau ≤ 4 com x em passo constante.
FINITE_DIFFERENCE_4_WEIGHTS = np.array([1.0, -5.0, 10.0, -10.0, 5.0])


def last_value(windows: np.ndarray) -> np.ndarray:
    """Repete o último valor visto."""
    return windows[:, -1]


def linear_trend(windows: np.ndarray) -> np.ndarray:
    """Segue a reta dos dois últimos valores: y[n] + (y[n] - y[n-1])."""
    return 2 * windows[:, -1] - windows[:, -2]


def finite_difference_4(windows: np.ndarray) -> np.ndarray:
    """Prolonga o polinômio de grau 4 que passa pelos 5 últimos valores."""
    return windows[:, -5:] @ FINITE_DIFFERENCE_4_WEIGHTS


BASELINES: dict[str, Model] = {
    "último valor": FormulaModel(last_value),
    "reta dos 2 últimos": FormulaModel(linear_trend),
    "diferenças finitas grau 4": FormulaModel(finite_difference_4),
}
