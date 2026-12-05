"""Gráfico de um modelo no problema f(x): a curva real contra a curva de cada modelo."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from function_predictor.generators import FunctionInstance
from function_predictor.model import Model
from function_predictor.problems.fx.curve import (
    OUTSIDE_END,
    TRAIN_END,
    TRAIN_START,
    TRAIN_X,
    Normalization,
)
from function_predictor.problems.fx.found import FOUND_END, FOUND_X


def plot_curves(
    models: dict[str, Model],
    function: FunctionInstance,
    normalization: Normalization,
    ax: Axes | None = None,
) -> Axes:
    """Curva real e curva de cada modelo de x = 0 até o fim do "fora", na escala real.

    A faixa sombreada é o intervalo de treino e os pontos são os dados de treino.
    O eixo vertical acompanha a curva real: um modelo que explode fora do intervalo sai do quadro.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 5))

    x = np.linspace(TRAIN_START, OUTSIDE_END, 600)
    y_real = function.generator(x)
    ax.axvspan(TRAIN_START, TRAIN_END, color="gray", alpha=0.12, label="faixa de treino")
    ax.plot(x, y_real, "k-", linewidth=2, label="função real")
    ax.plot(TRAIN_X, function.generator(TRAIN_X), "k.", markersize=3, alpha=0.5, label="pontos de treino")
    inputs = normalization.normalize_x(x).reshape(-1, 1)
    for name, model in models.items():
        ax.plot(x, normalization.denormalize_y(model.predict(inputs)), "--", linewidth=1.5, label=name)

    span = float(y_real.max() - y_real.min()) or 1.0
    ax.set_ylim(y_real.min() - 0.5 * span, y_real.max() + 0.5 * span)
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.set_title(function.name)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    return ax


def plot_found_curve(
    model: Model,
    function: FunctionInstance,
    normalization: Normalization,
    ax: Axes | None = None,
) -> Axes:
    """Curva real e curva do modelo de x = 0 até o fim da grade do critério, na escala real.

    A faixa sombreada é o intervalo de treino. O eixo vertical acompanha a curva real.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 5))

    y_real = function.generator(FOUND_X)
    inputs = normalization.normalize_x(FOUND_X).reshape(-1, 1)
    with np.errstate(over="ignore", invalid="ignore"):
        y_model = normalization.denormalize_y(model.predict(inputs))
    ax.axvspan(TRAIN_START, TRAIN_END, color="gray", alpha=0.12, label="faixa de treino")
    ax.plot(FOUND_X, y_real, "k-", linewidth=2, label="função real")
    ax.plot(FOUND_X, y_model, "--", linewidth=1.5, label="modelo")

    span = float(y_real.max() - y_real.min()) or 1.0
    ax.set_ylim(y_real.min() - 0.5 * span, y_real.max() + 0.5 * span)
    ax.set_xlim(TRAIN_START, FOUND_END)
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.set_title(function.name)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    return ax
