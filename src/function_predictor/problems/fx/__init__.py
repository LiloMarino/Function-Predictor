"""Problema f(x): o modelo vê x e prevê f(x), numa instância fixa de uma das funções do gerador.

Um treino por função, treinado por qualquer método do comando `train`:

    uv run train --problem fx --function sine --method neat --run seno_neat
    uv run train --problem fx --function quadratic --method mlp --run quadratica_mlp

O treino usa 200 pontos com x de 0 a 40. Dois conjuntos nunca vistos medem o modelo:
"dentro" (os pontos entre dois pontos de treino vizinhos) e "fora" (x de 40 a 60).
"""

from __future__ import annotations

import argparse

from function_predictor.problem import DataSet, ProblemOptions
from function_predictor.problems.fx.curve import (
    FUNCTION_NAMES,
    INSIDE_X,
    OUTSIDE_X,
    TRAIN_X,
    build_data_set,
    build_function,
    normalization_of,
)
from function_predictor.run_state import InvalidSettings

FUNCTION_KEY = "function"


def function_of(options: ProblemOptions) -> str:
    """A função do treino, gravada nas opções do problema."""
    function = dict(options).get(FUNCTION_KEY)
    if function is None:
        raise InvalidSettings(
            f"O problema 'fx' precisa de --function, uma destas: {', '.join(FUNCTION_NAMES)}."
        )
    return function


class FxProblem:
    name = "fx"
    folder = "fx"
    summary = "vê x e prevê f(x), numa das 8 funções"
    option_names = (FUNCTION_KEY,)

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        group = parser.add_argument_group("opções do problema fx")
        group.add_argument(
            "--function",
            choices=FUNCTION_NAMES,
            help="a função a aproximar (obrigatória num treino novo; num treino salvo, a gravada)",
        )

    def read_options(self, args: argparse.Namespace) -> ProblemOptions:
        return () if args.function is None else ((FUNCTION_KEY, args.function),)

    def train_set(self, options: ProblemOptions) -> DataSet:
        function = build_function(function_of(options))
        return build_data_set(function, normalization_of(function), TRAIN_X)

    def test_sets(self, options: ProblemOptions) -> dict[str, DataSet]:
        function = build_function(function_of(options))
        normalization = normalization_of(function)
        return {
            "dentro": build_data_set(function, normalization, INSIDE_X),
            "fora": build_data_set(function, normalization, OUTSIDE_X),
        }


FX = FxProblem()
