"""O contrato de um modelo treinado, igual para qualquer método.

Todo modelo recebe linhas de entradas no espaço do conjunto de dados e devolve um
alvo por linha. É por esta interface que o notebook e as réguas comparam métodos.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from function_predictor.problem import DataSet


class Model(Protocol):
    def predict(self, inputs: np.ndarray) -> np.ndarray:
        """Alvos previstos, um por linha de `inputs` (n, k)."""
        ...


@dataclass(frozen=True, slots=True)
class FormulaModel:
    """Uma fórmula fixa sobre as entradas, como as réguas."""

    formula: Callable[[np.ndarray], np.ndarray]

    def predict(self, inputs: np.ndarray) -> np.ndarray:
        return self.formula(inputs)


def model_mse(model: Model, data: DataSet) -> float:
    """MSE médio de um modelo sobre todas as linhas.

    Qualquer método e as réguas passam por este mesmo caminho, então os números
    são diretamente comparáveis.
    """
    if len(data.targets) == 0:
        return float("inf")

    with np.errstate(over="ignore", invalid="ignore"):
        return float(np.mean((model.predict(data.inputs) - data.targets) ** 2))
