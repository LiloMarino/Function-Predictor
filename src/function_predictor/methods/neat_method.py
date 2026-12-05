"""Método NEAT: evolui a forma e os pesos da rede, com ou sem a afinação por gradiente."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import neat

from function_predictor.model import Model
from function_predictor.neat_core.evaluator import NetworkModel
from function_predictor.neat_core.trainer import (
    TrainingState,
    build_config,
    load_state,
    resolve_settings,
    run_training,
    scored_genome,
)
from function_predictor.neat_core.tuner import LAMARCKIAN, TUNE_MODES
from function_predictor.problem import DataSet, Problem, ProblemOptions
from function_predictor.run_state import resolve_problem_options


def parse_override(text: str) -> tuple[str, str]:
    key, separator, value = text.partition("=")
    if not separator or not key.strip():
        raise argparse.ArgumentTypeError(f"esperado chave=valor, recebido '{text}'")
    return key.strip(), value.strip()


class NeatMethod:
    name = "neat"
    option_names = ("generations", "patience", "tune_steps", "tune_mode", "set")

    def owns(self, state: Any) -> bool:
        return isinstance(state, TrainingState)

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        group = parser.add_argument_group("opções do método neat")
        group.add_argument(
            "--generations", type=int, help="gerações a rodar nesta sessão (padrão: até o Ctrl+C)"
        )
        group.add_argument(
            "--patience",
            type=int,
            help="para depois de N gerações sem o melhor genoma melhorar (padrão: não para)",
        )
        group.add_argument(
            "--tune-steps",
            type=int,
            help="passos de Adam nos pesos de cada genoma antes do fitness (padrão: 0, o NEAT puro)",
        )
        group.add_argument(
            "--tune-mode",
            choices=TUNE_MODES,
            help=f"o que a afinação faz com o genoma (padrão: {LAMARCKIAN}); só vale com --tune-steps maior que 0",
        )
        group.add_argument(
            "--set",
            type=parse_override,
            action="append",
            metavar="CHAVE=VALOR",
            help="sobrepõe uma chave do config/neat.cfg, ex.: --set conn_add_prob=0.8 (repetível)",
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
    ) -> None:
        state = load_state(state_path) if state_path.exists() else None
        settings = resolve_settings(
            state.settings if state else None,
            tune_steps=args.tune_steps,
            tune_mode=args.tune_mode,
            overrides=dict(args.set or []),
            seed=seed,
        )
        problem_options = resolve_problem_options(state.problem_options if state else None, problem_options)
        train_set = problem.train_set(problem_options)
        build_config(settings, train_set.inputs.shape[1])
        shown_path = os.path.relpath(state_path)
        if state:
            print(f"Continuando '{run}' da geração {state.generation} ({shown_path})")
        else:
            print(f"Treino novo '{run}', salvo a cada geração em {shown_path}")
        print("Ctrl+C pausa; rodar o mesmo comando de novo continua.\n")
        state = run_training(
            train_set,
            state_path,
            n_generations=args.generations,
            patience=args.patience,
            minutes=minutes,
            settings=settings,
            problem_options=problem_options,
        )
        if state is None or state.best_genome is None or state.best_genome.fitness is None:
            return

        fitness = state.best_genome.fitness
        print(
            f"\nSalvo: '{run}', {state.generation} gerações. "
            f"Melhor fitness {fitness:.4f} (MSE {1 / fitness - 1:.4f})."
        )

    def model(self, state: TrainingState, train_set: DataSet) -> Model:
        if state.best_genome is None:
            raise ValueError("O treino ainda não terminou nenhuma geração.")
        genome = scored_genome(state, state.best_genome, train_set)
        return NetworkModel(neat.nn.FeedForwardNetwork.create(genome, state.config))


NEAT = NeatMethod()
