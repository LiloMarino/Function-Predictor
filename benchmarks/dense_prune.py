"""Rede grande treinada por gradiente e podada por magnitude, como régua para o NEAT.

Treina um MLP 10-50-50-50-1 (tanh nas ocultas, saída identity) com Adam na CPU e o
poda aos poucos: zera os menores pesos (em |w|, somando todas as camadas), retreina com
a máscara fixa e repete até o MSE de validação passar da tolerância (HYPERPARAMETERS) sobre o da rede cheia.
Lê as janelas de benchmarks/data/next_value.npz (ver export_dataset.py) e compara com as
linhas de base de function_predictor.baselines nas mesmas janelas de teste.

    uv run --group torch python benchmarks/dense_prune.py --seed 1
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from function_predictor.baselines import BASELINES
from function_predictor.neat_core.evaluator import WindowSet, predictor_mse

BENCH_DIR = Path(__file__).resolve().parent
DATASET_PATH = BENCH_DIR / "data" / "next_value.npz"
RESULTS_DIR = BENCH_DIR / "results"

HIDDEN_SIZES = (50, 50, 50)
HYPERPARAMETERS = {
    "hidden_sizes": list(HIDDEN_SIZES),
    "optimizer": "adam",
    "learning_rate": 1e-3,
    "batch_size": 128,
    "max_epochs": 300,
    "patience": 20,
    "validation_fraction": 0.2,
    "prune_fraction": 0.2,
    "tolerance": 1.10,
    "threads": 1,
}
ALL_CATEGORIES = "todas"


def build_network(num_inputs: int) -> nn.Sequential:
    sizes = (num_inputs, *HIDDEN_SIZES)
    layers: list[nn.Module] = []
    for n_in, n_out in zip(sizes[:-1], sizes[1:], strict=True):
        layers += [nn.Linear(n_in, n_out), nn.Tanh()]
    layers.append(nn.Linear(sizes[-1], 1))
    return nn.Sequential(*layers)


def weight_layers(net: nn.Sequential) -> list[nn.Linear]:
    return [m for m in net if isinstance(m, nn.Linear)]


def live_connections(net: nn.Sequential) -> int:
    """Conexão viva é peso diferente de zero; o bias fica de fora."""
    return sum(int((layer.weight != 0).sum()) for layer in weight_layers(net))


def predict(net: nn.Sequential, windows: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return net(torch.from_numpy(windows).float()).squeeze(1).double().numpy()


def mse(net: nn.Sequential, window_set: WindowSet) -> float:
    return float(np.mean((predict(net, window_set.windows) - window_set.targets) ** 2))


def split_by_sequence(
    train: WindowSet, sequence_ids: np.ndarray, seed: int
) -> tuple[WindowSet, WindowSet, int]:
    """Sequências inteiras vão para a validação: janelas vizinhas dividem 9 dos 10 valores."""
    unique_ids = np.unique(sequence_ids)
    n_validation = round(HYPERPARAMETERS["validation_fraction"] * len(unique_ids))
    validation_ids = np.random.default_rng(seed).choice(unique_ids, size=n_validation, replace=False)
    is_validation = np.isin(sequence_ids, validation_ids)
    return (
        WindowSet(train.windows[~is_validation], train.targets[~is_validation]),
        WindowSet(train.windows[is_validation], train.targets[is_validation]),
        n_validation,
    )


def train_until_validation_stalls(
    net: nn.Sequential,
    masks: list[torch.Tensor],
    fit: WindowSet,
    validation: WindowSet,
    generator: torch.Generator,
) -> int:
    """Adam com a máscara aplicada a cada passo; devolve a rede ao melhor peso da validação.

    Retorna o número de épocas rodadas.
    """
    optimizer = torch.optim.Adam(net.parameters(), lr=HYPERPARAMETERS["learning_rate"])
    windows = torch.from_numpy(fit.windows).float()
    targets = torch.from_numpy(fit.targets).float()
    batch_size = HYPERPARAMETERS["batch_size"]

    best_mse = float("inf")
    best_state = copy.deepcopy(net.state_dict())
    stalled = 0
    epoch = 0
    for epoch in range(1, HYPERPARAMETERS["max_epochs"] + 1):
        order = torch.randperm(len(targets), generator=generator)
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            optimizer.zero_grad()
            loss = torch.mean((net(windows[batch]).squeeze(1) - targets[batch]) ** 2)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                for layer, mask in zip(weight_layers(net), masks, strict=True):
                    layer.weight.mul_(mask)

        validation_mse = mse(net, validation)
        if validation_mse < best_mse:
            best_mse = validation_mse
            best_state = copy.deepcopy(net.state_dict())
            stalled = 0
        else:
            stalled += 1
            if stalled >= HYPERPARAMETERS["patience"]:
                break

    net.load_state_dict(best_state)
    return epoch


def prune_smallest(net: nn.Sequential, masks: list[torch.Tensor]) -> None:
    """Zera a fração prune_fraction dos pesos vivos de menor |w|, com um único corte global."""
    layers = weight_layers(net)
    alive = torch.cat(
        [layer.weight.detach().abs()[mask.bool()] for layer, mask in zip(layers, masks, strict=True)]
    )
    n_prune = max(1, round(HYPERPARAMETERS["prune_fraction"] * len(alive)))
    cutoff = torch.kthvalue(alive, n_prune).values
    with torch.no_grad():
        for layer, mask in zip(layers, masks, strict=True):
            mask[layer.weight.abs() <= cutoff] = 0.0
            layer.weight.mul_(mask)


def table_by_category(
    predictors: dict[str, np.ndarray], test: WindowSet, categories: np.ndarray
) -> dict[str, dict[str, float]]:
    """MSE de cada preditor por categoria; "janelas" guarda o tamanho da amostra."""
    table: dict[str, dict[str, float]] = {}
    for category in [*sorted(np.unique(categories).tolist()), ALL_CATEGORIES]:
        selected = (
            np.ones(len(categories), dtype=bool) if category == ALL_CATEGORIES else categories == category
        )
        row = {
            name: float(np.mean((pred[selected] - test.targets[selected]) ** 2))
            for name, pred in predictors.items()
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

    # Semente única controla inicialização, sorteio da validação e embaralhamento
    torch.set_num_threads(HYPERPARAMETERS["threads"])
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)

    data = np.load(DATASET_PATH)
    test = WindowSet(data["test_windows"], data["test_targets"])
    test_categories = data["test_categories"]
    fit, validation, n_validation_sequences = split_by_sequence(
        WindowSet(data["train_windows"], data["train_targets"]),
        data["train_sequence_ids"],
        args.seed,
    )

    started = time.perf_counter()
    net = build_network(fit.windows.shape[1])
    masks = [torch.ones_like(layer.weight) for layer in weight_layers(net)]
    full_connections = live_connections(net)

    epochs = train_until_validation_stalls(net, masks, fit, validation, generator)
    full_net = copy.deepcopy(net)
    full_validation_mse = mse(net, validation)
    limit = HYPERPARAMETERS["tolerance"] * full_validation_mse
    curve = [
        {
            "round": 0,
            "live_connections": full_connections,
            "live_percent": 100.0,
            "validation_mse": full_validation_mse,
            "test_mse": mse(net, test),
            "epochs": epochs,
        }
    ]

    # A rede podada é a última cujo MSE de validação ainda cabe no limite
    pruned_net = full_net
    pruned_round = 0
    while live_connections(net) > 1:
        prune_smallest(net, masks)
        epochs = train_until_validation_stalls(net, masks, fit, validation, generator)
        connections = live_connections(net)
        validation_mse = mse(net, validation)
        curve.append(
            {
                "round": len(curve),
                "live_connections": connections,
                "live_percent": 100.0 * connections / full_connections,
                "validation_mse": validation_mse,
                "test_mse": mse(net, test),
                "epochs": epochs,
            }
        )
        if validation_mse > limit:
            break
        pruned_net = copy.deepcopy(net)
        pruned_round = curve[-1]["round"]
    seconds = time.perf_counter() - started

    predictors = {
        "rede cheia": predict(full_net, test.windows),
        "rede podada": predict(pruned_net, test.windows),
        **{name: np.array([fn(w) for w in test.windows]) for name, fn in BASELINES.items()},
    }
    table = table_by_category(predictors, test, test_categories)
    baseline_mse = {name: predictor_mse(fn, test) for name, fn in BASELINES.items()}

    result = {
        "engine": "dense-prune",
        "seed": args.seed,
        "hyperparameters": HYPERPARAMETERS,
        "validation_sequences": n_validation_sequences,
        "validation_windows": len(validation.targets),
        "full": {
            "live_connections": full_connections,
            "validation_mse": full_validation_mse,
            "test_mse": table[ALL_CATEGORIES]["rede cheia"],
        },
        "pruned": {
            "round": pruned_round,
            "live_connections": live_connections(pruned_net),
            "validation_mse": curve[pruned_round]["validation_mse"],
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
        f"semente {args.seed}: cheia {full_connections} conexões, MSE teste {result['full']['test_mse']:.4f}; "
        f"podada {result['pruned']['live_connections']} conexões ({pruned_round} rodadas), "
        f"MSE teste {result['pruned']['test_mse']:.4f}; {seconds:.0f} s"
    )
    print(format_table(table))


if __name__ == "__main__":
    main()
