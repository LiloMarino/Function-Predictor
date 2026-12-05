"""Lado neat-python do benchmark F3: CPU, um núcleo, avaliador vetorizado.

Roda um número fixo de gerações com o config/neat.cfg (só população e semente
mudam) e grava o tempo de cada geração e o MSE de teste do melhor genoma.

    uv run python benchmarks/neat_python_bench.py --pop 1000 --seed 1 --generations 100
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import neat
import numpy as np
from neat.reporting import BaseReporter

from function_predictor.neat_core.evaluator import evaluate_genome, network_predictions
from function_predictor.neat_core.trainer import load_config
from function_predictor.problem import DataSet

BENCH_DIR = Path(__file__).resolve().parent
DATASET_PATH = BENCH_DIR / "data" / "next_value.npz"
RESULTS_DIR = BENCH_DIR / "results"


class GenerationTimer(BaseReporter):
    """Tempo de relógio de cada geração inteira: avaliação, reprodução e especiação."""

    def __init__(self) -> None:
        self.started = 0.0
        self.seconds: list[float] = []
        self.species: list[int] = []

    def start_generation(self, generation: int) -> None:
        self.started = time.perf_counter()

    def end_generation(self, config, population, species_set) -> None:
        self.seconds.append(time.perf_counter() - self.started)
        self.species.append(len(species_set.species))


def mse(net: neat.nn.FeedForwardNetwork, data: DataSet) -> float:
    with np.errstate(over="ignore", invalid="ignore"):
        return float(np.mean((network_predictions(net, data.inputs) - data.targets) ** 2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pop", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--generations", type=int, required=True)
    args = parser.parse_args()

    data = np.load(DATASET_PATH)
    train = DataSet(data["train_windows"], data["train_targets"], data["train_sequence_ids"])
    test = DataSet(data["test_windows"], data["test_targets"], data["test_categories"])

    config = load_config()
    config.pop_size = args.pop
    config.seed = args.seed
    config.no_fitness_termination = True

    def eval_genomes(genomes, config):
        for _, genome in genomes:
            genome.fitness = evaluate_genome(genome, config, train)

    population = neat.Population(config)
    timer = GenerationTimer()
    population.add_reporter(timer)
    population.run(eval_genomes, args.generations)

    best = population.best_genome
    net = neat.nn.FeedForwardNetwork.create(best, config)
    result = {
        "engine": "neat-python",
        "pop": args.pop,
        "seed": args.seed,
        "generations": args.generations,
        "seconds_per_generation": timer.seconds,
        "species_per_generation": timer.species,
        "best_train_mse": mse(net, train),
        "best_test_mse": mse(net, test),
        "best_nodes": len(best.nodes),
        "best_enabled_conns": sum(c.enabled for c in best.connections.values()),
        "largest_final_nodes": max(len(g.nodes) for g in population.population.values()),
        "largest_final_conns": max(len(g.connections) for g in population.population.values()),
    }

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"neat_python_pop{args.pop}_seed{args.seed}.json"
    out.write_text(json.dumps(result, indent=1))
    print(
        f"neat-python pop {args.pop} seed {args.seed}: "
        f"mediana {np.median(timer.seconds):.3f} s/geração, MSE teste {result['best_test_mse']:.5f}"
    )


if __name__ == "__main__":
    main()
