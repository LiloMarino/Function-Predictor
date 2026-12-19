"""Rede grande treinada por gradiente e podada por magnitude, como régua para o NEAT.

É o método `mlp` (function_predictor.mlp_core) sobre as janelas de
benchmarks/data/next_value.npz (ver export_dataset.py): um MLP 10-50-50-50-1 treinado
com Adam e podado até o MSE de validação passar da tolerância sobre o da rede cheia.
O resultado é comparado com as linhas de base do problema nas mesmas janelas de teste.

    uv run python benchmarks/dense_prune.py --seed 1
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np

from function_predictor.mlp_core import state as mlp_state
from function_predictor.mlp_core.state import MlpSettings
from function_predictor.mlp_core.trainer import (
    live_connections,
    run_mlp_training,
    split_by_group,
    weights_model,
)
from function_predictor.model import Model
from function_predictor.problem import DataSet
from function_predictor.problems.next_value.baselines import BASELINES

BENCH_DIR = Path(__file__).resolve().parent
DATASET_PATH = BENCH_DIR / "data" / "next_value.npz"
RESULTS_DIR = BENCH_DIR / "results"

HYPERPARAMETERS = {
    "hidden_sizes": list(mlp_state.DEFAULT_HIDDEN),
    "optimizer": "adam",
    "learning_rate": mlp_state.LEARNING_RATE,
    "batch_size": mlp_state.BATCH_SIZE,
    "max_epochs": mlp_state.MAX_EPOCHS,
    "patience": mlp_state.PATIENCE,
    "validation_fraction": mlp_state.VALIDATION_FRACTION,
    "prune_fraction": mlp_state.PRUNE_FRACTION,
    "tolerance": mlp_state.TOLERANCE,
    "threads": mlp_state.THREADS,
}
ALL_CATEGORIES = "todas"
TEST_SET_NAME = "teste"


def table_by_category(
    models: dict[str, Model], test: DataSet, categories: np.ndarray
) -> dict[str, dict[str, float]]:
    """MSE de cada modelo por categoria; "janelas" guarda o tamanho da amostra."""
    predictions = {name: model.predict(test.inputs) for name, model in models.items()}
    table: dict[str, dict[str, float]] = {}
    for category in [*sorted(np.unique(categories).tolist()), ALL_CATEGORIES]:
        selected = (
            np.ones(len(categories), dtype=bool) if category == ALL_CATEGORIES else categories == category
        )
        row = {
            name: float(np.mean((pred[selected] - test.targets[selected]) ** 2))
            for name, pred in predictions.items()
        }
        row["janelas"] = float(selected.sum())
        table[category] = row
    return table


def format_table(table: dict[str, dict[str, float]]) -> str:
    names = [name for name in next(iter(table.values())) if name != "janelas"]
    lines = [
        "| Categoria | Janelas | " + " | ".join(names) + " |",
        "| --- | --- | " + " | ".join("---" for _ in names) + " |",
    ]
    for category, row in table.items():
        lines.append(
            f"| {category} | {int(row['janelas'])} | " + " | ".join(f"{row[n]:.5f}" for n in names) + " |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    data = np.load(DATASET_PATH)
    train = DataSet(data["train_windows"], data["train_targets"], data["train_sequence_ids"])
    test = DataSet(data["test_windows"], data["test_targets"], data["test_categories"])
    validation = split_by_group(train, args.seed)[1]

    started = time.perf_counter()
    with tempfile.TemporaryDirectory() as folder:
        state, _ = run_mlp_training(
            train,
            Path(folder) / "state.pkl",
            MlpSettings(prune=True, seed=args.seed),
            test_sets={TEST_SET_NAME: test},
        )
    seconds = time.perf_counter() - started
    assert state is not None and state.full_net is not None and state.pruned_net is not None

    full_model = weights_model(state, state.full_net)
    pruned_model = weights_model(state, state.pruned_net)
    table = table_by_category(
        {"rede cheia": full_model, "rede podada": pruned_model, **BASELINES}, test, data["test_categories"]
    )
    baseline_mse = {name: table[ALL_CATEGORIES][name] for name in BASELINES}
    curve = [
        {
            "round": r.round,
            "live_connections": r.live_connections,
            "live_percent": r.live_percent,
            "validation_mse": r.validation_mse,
            "test_mse": None if r.test_mse is None else r.test_mse[TEST_SET_NAME],
            "epochs": r.epochs,
        }
        for r in state.curve
    ]

    result = {
        "engine": "dense-prune",
        "seed": args.seed,
        "hyperparameters": HYPERPARAMETERS,
        "validation_sequences": len(np.unique(validation.groups)),
        "validation_windows": len(validation.targets),
        "full": {
            "live_connections": live_connections(full_model.net),
            "validation_mse": curve[0]["validation_mse"],
            "test_mse": table[ALL_CATEGORIES]["rede cheia"],
        },
        "pruned": {
            "round": state.pruned_round,
            "live_connections": live_connections(pruned_model.net),
            "validation_mse": curve[state.pruned_round]["validation_mse"],
            "test_mse": table[ALL_CATEGORIES]["rede podada"],
        },
        "test_mse_by_category": table,
        "baseline_test_mse": baseline_mse,
        "prune_curve": curve,
        "seconds": seconds,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"dense_prune_seed{args.seed}.json"
    out.write_text(json.dumps(result, indent=1))

    print(
        f"semente {args.seed}: cheia {result['full']['live_connections']} conexões, "
        f"MSE teste {result['full']['test_mse']:.4f}; "
        f"podada {result['pruned']['live_connections']} conexões ({state.pruned_round} rodadas), "
        f"MSE teste {result['pruned']['test_mse']:.4f}; {seconds:.0f} s"
    )
    print(format_table(table))


if __name__ == "__main__":
    main()
