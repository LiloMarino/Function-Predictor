"""Gráficos de um modelo no problema "próximo valor": erro de cada passo e extrapolação."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from function_predictor.datasets import SequenceSample
from function_predictor.model import Model
from function_predictor.problems.next_value.windows import WINDOW_SIZE, one_step_errors, predict_sequence


def plot_one_step_errors(
    models: dict[str, Model],
    sequence: SequenceSample,
    ax: Axes | None = None,
) -> Axes:
    """Erro de cada previsão um passo à frente ao longo da sequência, em desvios da janela."""
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 4))

    steps = range(WINDOW_SIZE, len(sequence.y_values))
    for name, model in models.items():
        # O piso evita log(0) quando a previsão é exata.
        errors = np.maximum(one_step_errors(model, sequence.y_values), 1e-12)
        ax.plot(steps, errors, linewidth=1.5, label=name)

    ax.set_yscale("log")
    ax.set_xlabel("Passo previsto")
    ax.set_ylabel("Erro (desvios da janela)")
    ax.set_title(sequence.function_name)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, which="both")
    return ax


def plot_extrapolation(
    models: dict[str, Model],
    sequence: SequenceSample,
    n_known: int,
    ax: Axes | None = None,
) -> Axes:
    """Cada modelo continua a sequência sozinho a partir dos `n_known` primeiros valores.

    A parte da sequência depois de `n_known` é a continuação real, para comparar.
    O eixo vertical acompanha a sequência real: um modelo que explode sai do quadro.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 4))

    y = sequence.y_values
    known, future = y[:n_known], y[n_known:]
    future_steps = range(n_known, len(y))

    ax.plot(range(n_known), known, "k-", linewidth=1.5, label="conhecido")
    ax.plot(future_steps, future, "k:", linewidth=1.5, label="continuação real")
    for name, model in models.items():
        extra = predict_sequence(model, known, n_steps=len(future))
        ax.plot(future_steps, extra, "--", marker="o", markersize=3, linewidth=1.2, label=name)

    span = float(y.max() - y.min()) or 1.0
    ax.set_ylim(y.min() - 0.3 * span, y.max() + 0.3 * span)
    ax.axvline(x=n_known - 0.5, color="gray", linestyle=":", alpha=0.7)
    ax.set_xlabel("Passo")
    ax.set_ylabel("Valor")
    ax.set_title(sequence.function_name)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    return ax
