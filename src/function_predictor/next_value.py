"""Experimento "próximo valor": a rede vê uma janela da sequência e prevê o valor seguinte.

Os dados de treino e de teste do experimento e a linha de comando do treino:

    uv run train-next-value                    # treina até o Ctrl+C ou o fitness_threshold
    uv run train-next-value --generations 100  # roda mais 100 gerações e para
    uv run train-next-value --run trig         # outro treino, em outra pasta

Um treino que já tem estado salvo continua de onde parou.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from function_predictor import RUNS_DIR
from function_predictor.datasets import (
    ALL_FUNCTIONS,
    DEFAULT_PARAM_RANGES,
    SequenceSample,
    build_balanced_dataset,
    generate_x_values,
)
from function_predictor.neat_core.trainer import load_state, run_training

NEXT_VALUE_RUNS_DIR = RUNS_DIR / "next_value"
DEFAULT_RUN = "main"

N_POINTS = 40
N_PER_FUNCTION = 25
N_TEST_PER_FUNCTION = 10
TRAIN_SEED = 42
TEST_SEED = 999


def build_train_sequences() -> list[SequenceSample]:
    return build_balanced_dataset(
        ALL_FUNCTIONS,
        DEFAULT_PARAM_RANGES,
        N_PER_FUNCTION,
        generate_x_values(N_POINTS),
        np.random.default_rng(TRAIN_SEED),
    )


def build_test_sequences(n_points: int = N_POINTS) -> list[SequenceSample]:
    """Sequências que o treino nunca vê.

    Os parâmetros sorteados não dependem de `n_points`: um `n_points` maior
    prolonga as mesmas funções, o que dá a continuação real para a extrapolação.
    """
    return build_balanced_dataset(
        ALL_FUNCTIONS,
        DEFAULT_PARAM_RANGES,
        N_TEST_PER_FUNCTION,
        generate_x_values(n_points),
        np.random.default_rng(TEST_SEED),
    )


def run_state_path(run: str = DEFAULT_RUN) -> Path:
    return NEXT_VALUE_RUNS_DIR / run / "state.pkl"


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="train-next-value",
        description="Treina o NEAT que prevê o próximo valor, salvando o estado a cada geração.",
    )
    parser.add_argument("--run", default=DEFAULT_RUN, help="nome do treino (pasta em runs/next_value/)")
    parser.add_argument(
        "--generations", type=int, help="gerações a rodar nesta sessão (padrão: até o Ctrl+C)"
    )
    parser.add_argument(
        "--patience",
        type=int,
        help="para depois de N gerações sem o melhor genoma melhorar (padrão: não para)",
    )
    args = parser.parse_args()

    state_path = run_state_path(args.run)
    shown_path = os.path.relpath(state_path)
    if state_path.exists():
        print(f"Continuando '{args.run}' da geração {load_state(state_path).generation} ({shown_path})")
    else:
        print(f"Treino novo '{args.run}', salvo a cada geração em {shown_path}")
    print("Ctrl+C pausa; rodar o mesmo comando de novo continua.\n")

    state = run_training(
        build_train_sequences(),
        state_path,
        n_generations=args.generations,
        patience=args.patience,
    )
    if state is None or state.best_genome is None or state.best_genome.fitness is None:
        return

    fitness = state.best_genome.fitness
    print(
        f"\nSalvo: '{args.run}', {state.generation} gerações. "
        f"Melhor fitness {fitness:.4f} (MSE {1 / fitness - 1:.4f})."
    )


if __name__ == "__main__":
    main()
