"""Janelas do problema "próximo valor": montagem, normalização e previsões passo a passo.

Cada janela são `WINDOW_SIZE` valores seguidos de uma sequência, normalizados pelos
próprios valores, e o alvo (o valor seguinte) vai para a mesma escala: o modelo só
enxerga o passado. O erro é medido nessa escala, em desvios-padrão da janela.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from function_predictor.datasets import SequenceSample
from function_predictor.model import Model, model_mse
from function_predictor.problem import DataSet

WINDOW_SIZE = 10

_EPS = 1e-8


def window_labels() -> list[str]:
    """O rótulo de cada entrada da rede na ordem de chaves do NEAT (-n, …, -1): do valor mais recente ao mais antigo."""
    return ["y[n]", *(f"y[n-{i}]" for i in range(1, WINDOW_SIZE))]


def normalize_window(window: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Z-score da janela. Retorna (janela_normalizada, média, desvio)."""
    mean = float(np.mean(window))
    std = float(np.std(window)) + _EPS
    return (window - mean) / std, mean, std


def build_data_set(sequences: Sequence[SequenceSample]) -> DataSet:
    """Todas as janelas normalizadas das sequências; o grupo de cada janela é o índice da sequência."""
    windows: list[np.ndarray] = []
    targets: list[float] = []
    groups: list[int] = []

    for index, sample in enumerate(sequences):
        y = sample.y_values
        for i in range(len(y) - WINDOW_SIZE):
            window_norm, mean, std = normalize_window(y[i : i + WINDOW_SIZE])
            windows.append(window_norm)
            targets.append((float(y[i + WINDOW_SIZE]) - mean) / std)
            groups.append(index)

    return DataSet(
        inputs=np.array(windows).reshape(-1, WINDOW_SIZE),
        targets=np.array(targets),
        groups=np.array(groups, dtype=int),
    )


def mse_by_category(
    models: dict[str, Model],
    sequences: Sequence[SequenceSample],
) -> dict[str, dict[str, float]]:
    """MSE de cada modelo em cada família. A chave "janelas" guarda o tamanho da amostra."""
    table: dict[str, dict[str, float]] = {}
    categories = sorted({s.category for s in sequences})

    for category in [*categories, "todas"]:
        subset = [s for s in sequences if category in ("todas", s.category)]
        data = build_data_set(subset)
        row = {name: model_mse(model, data) for name, model in models.items()}
        row["janelas"] = float(len(data.targets))
        table[category] = row

    return table


def predict_sequence(model: Model, y_known: np.ndarray, n_steps: int = 1) -> np.ndarray:
    """Prevê n_steps valores além de y_known, realimentando as próprias previsões."""
    if len(y_known) < WINDOW_SIZE:
        raise ValueError(f"y_known precisa ter pelo menos {WINDOW_SIZE} valores")

    history = list(map(float, y_known[-WINDOW_SIZE:]))
    predictions: list[float] = []

    for _ in range(n_steps):
        window_norm, mean, std = normalize_window(np.array(history[-WINDOW_SIZE:]))
        pred = float(model.predict(window_norm[np.newaxis, :])[0]) * std + mean
        predictions.append(pred)
        history.append(pred)

    return np.array(predictions)


def one_step_errors(model: Model, y: np.ndarray) -> np.ndarray:
    """Erro absoluto de cada previsão um passo à frente, em desvios-padrão da janela."""
    errors: list[float] = []
    for i in range(len(y) - WINDOW_SIZE):
        window_norm, mean, std = normalize_window(y[i : i + WINDOW_SIZE])
        prediction = float(model.predict(window_norm[np.newaxis, :])[0])
        errors.append(abs(prediction - (float(y[i + WINDOW_SIZE]) - mean) / std))
    return np.array(errors)
