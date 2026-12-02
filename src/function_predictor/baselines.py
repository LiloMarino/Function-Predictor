"""Preditores de referência para comparar com a rede evoluída.

Todos recebem a janela normalizada e devolvem a previsão na mesma escala, o
mesmo contrato de `evaluator.WindowPredictor`. Os três são somas ponderadas da
janela com pesos que somam 1, e por isso dão a mesma resposta com ou sem
normalização.
"""

from __future__ import annotations

import numpy as np

from function_predictor.neat_core.evaluator import WindowPredictor

# Coeficientes da recorrência Δ⁵y = 0, aplicados do valor mais antigo ao mais recente:
# y[n+1] = y[n-4] - 5·y[n-3] + 10·y[n-2] - 10·y[n-1] + 5·y[n].
# Ela é exata para qualquer polinômio de grau ≤ 4 com x em passo constante.
FINITE_DIFFERENCE_4_WEIGHTS = np.array([1.0, -5.0, 10.0, -10.0, 5.0])


def last_value(window: np.ndarray) -> float:
    """Repete o último valor visto."""
    return float(window[-1])


def linear_trend(window: np.ndarray) -> float:
    """Segue a reta dos dois últimos valores: y[n] + (y[n] - y[n-1])."""
    return float(2 * window[-1] - window[-2])


def finite_difference_4(window: np.ndarray) -> float:
    """Prolonga o polinômio de grau 4 que passa pelos 5 últimos valores."""
    return float(FINITE_DIFFERENCE_4_WEIGHTS @ window[-5:])


BASELINES: dict[str, WindowPredictor] = {
    "último valor": last_value,
    "reta dos 2 últimos": linear_trend,
    "diferenças finitas grau 4": finite_difference_4,
}
