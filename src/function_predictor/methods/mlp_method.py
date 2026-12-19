"""Método MLP: rede comum treinada por gradiente e podada por magnitude."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from function_predictor.mlp_core.state import DEFAULT_HIDDEN, MlpState, resolve_settings
from function_predictor.model import Model
from function_predictor.problem import DataSet, Problem, ProblemOptions
from function_predictor.run_state import load_state_file, resolve_problem_options


def parse_hidden(text: str) -> tuple[int, ...]:
    try:
        return tuple(int(part) for part in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"esperado tamanhos separados por vírgula, ex.: 50,50,50; recebido '{text}'") from None


class MlpMethod:
    name = "mlp"
    summary = "rede densa treinada com Adam e depois podada"
    option_names = ("hidden", "prune")

    def owns(self, state: Any) -> bool:
        return isinstance(state, MlpState)

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        group = parser.add_argument_group("opções do método mlp")
        group.add_argument(
            "--hidden",
            type=parse_hidden,
            metavar="TAMANHOS",
            help=f"neurônios de cada camada oculta, separados por vírgula (padrão: {','.join(map(str, DEFAULT_HIDDEN))})",
        )
        group.add_argument(
            "--prune",
            action=argparse.BooleanOptionalAction,
            help="poda a rede depois de treinada (padrão: poda; --no-prune fica com a rede cheia)",
        )

    def train(
        self,
        problem: Problem,
        problem_options: ProblemOptions,
        run: str,
        state_path: Path,
        seed: int | None,
        minutes: float | None,
        args: argparse.Namespace,
    ) -> bool:
        # O PyTorch carrega só quando o método treina: o NEAT puro e o notebook
        # dispensam os segundos de importação.
        from function_predictor.mlp_core.trainer import run_mlp_training

        state: MlpState | None = load_state_file(state_path) if state_path.exists() else None
        settings = resolve_settings(
            state.settings if state else None, hidden=args.hidden, prune=args.prune, seed=seed
        )
        problem_options = resolve_problem_options(state.problem_options if state else None, problem_options)
        train_set = problem.train_set(problem_options)
        shown_path = os.path.relpath(state_path)
        if state:
            print(f"Continuando '{run}' da rodada {state.round}, época {state.epoch} ({shown_path})")
        else:
            print(f"Treino novo '{run}', salvo a cada época em {shown_path}")
        print("Ctrl+C pausa; rodar o mesmo comando de novo continua.\n")
        state, interrupted = run_mlp_training(
            train_set,
            state_path,
            settings=settings,
            minutes=minutes,
            problem_options=problem_options,
        )
        if state is None or not state.curve:
            return interrupted

        pruned = state.curve[state.pruned_round]
        print(
            f"\nSalvo: '{run}', rodada {state.round}{' (terminou)' if state.finished else ''}. "
            f"Rede escolhida: rodada {pruned.round}, {pruned.live_connections} conexões vivas "
            f"({pruned.live_percent:.1f}%), MSE de validação {pruned.validation_mse:.5f}."
        )
        return interrupted

    def model(self, state: MlpState, train_set: DataSet) -> Model:
        from function_predictor.mlp_core.trainer import pruned_model

        return pruned_model(state)


MLP = MlpMethod()
