"""Exporta as janelas de treino e de teste do experimento "próximo valor" para um .npz.

Os dois lados do benchmark (neat-python no Windows, TensorNEAT no WSL) leem este
mesmo arquivo, então avaliam exatamente as mesmas janelas e alvos.

    uv run python benchmarks/export_dataset.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from function_predictor.neat_core.evaluator import build_window_set
from function_predictor.neat_core.trainer import load_config
from function_predictor.next_value import build_test_sequences, build_train_sequences

DATASET_PATH = Path(__file__).resolve().parent / "data" / "next_value.npz"


def main() -> None:
    size = load_config().genome_config.num_inputs
    train = build_window_set(build_train_sequences(), size)
    test = build_window_set(build_test_sequences(), size)

    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        DATASET_PATH,
        train_windows=train.windows,
        train_targets=train.targets,
        test_windows=test.windows,
        test_targets=test.targets,
    )
    print(f"{len(train.targets)} janelas de treino, {len(test.targets)} de teste em {DATASET_PATH.name}")


if __name__ == "__main__":
    main()
