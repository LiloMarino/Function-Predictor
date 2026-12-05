"""Experimento "próximo valor": a rede vê uma janela da sequência e prevê o valor seguinte.

Os dados de treino e de teste do experimento e a linha de comando do treino:

    uv run train-next-value                    # treina até o Ctrl+C ou o fitness_threshold
    uv run train-next-value --generations 100  # roda mais 100 gerações e para
    uv run train-next-value --run trig         # outro treino, em outra pasta
    uv run train-next-value --tune-steps 20    # afina os pesos de cada genoma com 20 passos de Adam
    uv run train-next-value --set seed=1       # sobrepõe uma chave do config/neat.cfg
    uv run train-next-value --minutes 30       # para depois de 30 minutos de relógio

Um treino que já tem estado salvo continua de onde parou, com a afinação e as
sobreposições do cfg com que foi gravado.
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
from function_predictor.neat_core.trainer import (
    InvalidSettings,
    load_config,
    load_state,
    resolve_settings,
    run_training,
)
from function_predictor.neat_core.tuner import LAMARCKIAN, TUNE_MODES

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


def parse_override(text: str) -> tuple[str, str]:
    key, separator, value = text.partition("=")
    if not separator or not key.strip():
        raise argparse.ArgumentTypeError(f"esperado chave=valor, recebido '{text}'")
    return key.strip(), value.strip()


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
    parser.add_argument(
        "--minutes",
        type=float,
        help="para depois de M minutos de relógio, somando as sessões do mesmo treino (padrão: não para)",
    )
    parser.add_argument(
        "--tune-steps",
        type=int,
        help="passos de Adam nos pesos de cada genoma antes do fitness (padrão: 0, o NEAT puro)",
    )
    parser.add_argument(
        "--tune-mode",
        choices=TUNE_MODES,
        help=f"o que a afinação faz com o genoma (padrão: {LAMARCKIAN}); só vale com --tune-steps maior que 0",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        type=parse_override,
        action="append",
        metavar="CHAVE=VALOR",
        help="sobrepõe uma chave do config/neat.cfg, ex.: --set conn_add_prob=0.8 (repetível)",
    )
    args = parser.parse_args()

    state_path = run_state_path(args.run)
    shown_path = os.path.relpath(state_path)
    state = load_state(state_path) if state_path.exists() else None
    try:
        settings = resolve_settings(
            state.settings if state else None,
            tune_steps=args.tune_steps,
            tune_mode=args.tune_mode,
            overrides=dict(args.overrides or []),
        )
        load_config(overrides=dict(settings.overrides))
        if state:
            print(f"Continuando '{args.run}' da geração {state.generation} ({shown_path})")
        else:
            print(f"Treino novo '{args.run}', salvo a cada geração em {shown_path}")
        print("Ctrl+C pausa; rodar o mesmo comando de novo continua.\n")
        state = run_training(
            build_train_sequences(),
            state_path,
            n_generations=args.generations,
            patience=args.patience,
            minutes=args.minutes,
            settings=settings,
        )
    except InvalidSettings as error:
        parser.exit(2, f"{parser.prog}: erro: {error}\n")
    if state is None or state.best_genome is None or state.best_genome.fitness is None:
        return

    fitness = state.best_genome.fitness
    print(
        f"\nSalvo: '{args.run}', {state.generation} gerações. "
        f"Melhor fitness {fitness:.4f} (MSE {1 / fitness - 1:.4f})."
    )


if __name__ == "__main__":
    main()
