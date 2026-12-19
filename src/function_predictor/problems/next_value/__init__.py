"""Problema "próximo valor": o modelo vê uma janela da sequência e prevê o valor seguinte.

Os dados de treino e de teste do problema, treinados por qualquer método do comando
`train` (a linha de comando está em `function_predictor.train`):

    uv run train --problem next-value --method neat --run main
    uv run train --problem next-value --method mlp --run rede_podada
"""

from __future__ import annotations

import argparse

import numpy as np

from function_predictor.datasets import (
    ALL_FUNCTIONS,
    DEFAULT_PARAM_RANGES,
    SequenceSample,
    build_balanced_dataset,
    generate_x_values,
)
from function_predictor.problem import DataSet, ProblemOptions
from function_predictor.problems.next_value.windows import build_data_set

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


class NextValueProblem:
    name = "next-value"
    folder = "next_value"
    summary = "vê uma janela de valores e prevê o próximo"
    option_names = ()

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """O próximo valor não tem opções próprias."""

    def read_options(self, args: argparse.Namespace) -> ProblemOptions:
        return ()

    def train_set(self, options: ProblemOptions) -> DataSet:
        return build_data_set(build_train_sequences())

    def test_sets(self, options: ProblemOptions) -> dict[str, DataSet]:
        return {"teste": build_data_set(build_test_sequences())}


NEXT_VALUE = NextValueProblem()
