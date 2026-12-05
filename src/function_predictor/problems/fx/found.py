"""O critério "achou a fórmula": o modelo acerta a função real muito além do intervalo de treino.

A mesma função se escreve de jeitos diferentes (sin(x + π/2) é cos(x)), então o
critério olha os valores e não a forma: quem acerta de x = 0 a x = 120, três vezes
o intervalo de treino, com erro máximo de 0,01 desvio-padrão do y de treino
(1% da variação dos dados), achou a fórmula, escrita de qualquer jeito.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from function_predictor.generators import FunctionInstance
from function_predictor.model import Model
from function_predictor.problems.fx.curve import TRAIN_START, Normalization, build_data_set

FOUND_END = 120.0
N_FOUND = 2401
FOUND_TOLERANCE = 0.01

FOUND_X = np.linspace(TRAIN_START, FOUND_END, N_FOUND)


@dataclass(frozen=True, slots=True)
class FormulaCheck:
    """O maior erro do modelo na grade de 0 a 120 (em desvios do y de treino) e o veredito."""

    max_error: float
    found: bool


def check_formula(model: Model, function: FunctionInstance, normalization: Normalization) -> FormulaCheck:
    """Compara o modelo com a função real nos pontos de `FOUND_X`, na escala normalizada do problema.

    Um valor previsto fora do domínio do modelo (inf ou NaN) vale como "não achou".
    """
    data = build_data_set(function, normalization, FOUND_X)
    with np.errstate(over="ignore", invalid="ignore"):
        errors = np.abs(np.asarray(model.predict(data.inputs), dtype=float) - data.targets)
    max_error = float("inf") if not np.all(np.isfinite(errors)) else float(errors.max())
    return FormulaCheck(max_error=max_error, found=max_error < FOUND_TOLERANCE)
