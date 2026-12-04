"""Exporta as janelas de treino e de teste do experimento "próximo valor" para um .npz.

Os lados do benchmark (neat-python no Windows, TensorNEAT no WSL, rede densa podada)
leem este mesmo arquivo, então avaliam exatamente as mesmas janelas e alvos.
Cada janela de treino carrega o índice da sequência de origem, e cada janela de
teste carrega a categoria (família da função) da sua sequência.

    uv run python benchmarks/export_dataset.py
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from function_predictor.datasets import SequenceSample
from function_predictor.neat_core.evaluator import build_window_set
from function_predictor.neat_core.trainer import load_config
from function_predictor.next_value import build_test_sequences, build_train_sequences

DATASET_PATH = Path(__file__).resolve().parent / "data" / "next_value.npz"


def build_labeled_windows(
    sequences: Sequence[SequenceSample], size: int, labels: Sequence[int | str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Janelas, alvos e o rótulo de cada janela; o rótulo i vale para as janelas da sequência i."""
    sets = [build_window_set([sample], size) for sample in sequences]
    windows = np.concatenate([s.windows for s in sets])
    targets = np.concatenate([s.targets for s in sets])
    window_labels = np.concatenate(
        [np.full(len(s.targets), label) for s, label in zip(sets, labels, strict=True)]
    )
    return windows, targets, window_labels


def main() -> None:
    size = load_config().genome_config.num_inputs
    train_sequences = build_train_sequences()
    test_sequences = build_test_sequences()

    train_windows, train_targets, train_sequence_ids = build_labeled_windows(
        train_sequences, size, list(range(len(train_sequences)))
    )
    test_windows, test_targets, test_categories = build_labeled_windows(
        test_sequences, size, [s.category for s in test_sequences]
    )

    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        DATASET_PATH,
        train_windows=train_windows,
        train_targets=train_targets,
        test_windows=test_windows,
        test_targets=test_targets,
        train_sequence_ids=train_sequence_ids,
        test_categories=test_categories,
    )
    print(f"{len(train_targets)} janelas de treino, {len(test_targets)} de teste em {DATASET_PATH.name}")


if __name__ == "__main__":
    main()
