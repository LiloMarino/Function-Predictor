"""Método PySR: busca simbólica, que devolve uma fórmula em vez de uma rede."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from function_predictor.model import Model
from function_predictor.problem import DataSet, Problem, ProblemOptions
from function_predictor.pysr_core.state import DEFAULT_ITERATIONS, PysrState, resolve_settings
from function_predictor.run_state import load_state_file, resolve_problem_options


class PysrMethod:
    name = "pysr"
    summary = "busca simbólica: procura a fórmula"
    option_names = ("iterations", "parallel")

    def owns(self, state: Any) -> bool:
        return isinstance(state, PysrState)

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        group = parser.add_argument_group("opções do método pysr")
        group.add_argument(
            "--iterations",
            type=int,
            help=f"iterações a rodar nesta sessão (padrão: {DEFAULT_ITERATIONS}, o padrão do PySR)",
        )
        group.add_argument(
            "--parallel",
            action=argparse.BooleanOptionalAction,
            help=(
                "usa todos os núcleos, sem reprodutibilidade "
                "(padrão: um núcleo e determinístico, a mesma semente dá a mesma fórmula)"
            ),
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
        # O PySR carrega o Julia (alguns segundos, e na primeira vez a instalação) só quando o método treina.
        from function_predictor.pysr_core.trainer import hall_of_fame, run_pysr_training

        state: PysrState | None = load_state_file(state_path) if state_path.exists() else None
        settings = resolve_settings(
            state.settings if state else None, parallel=args.parallel, seed=seed
        )
        problem_options = resolve_problem_options(state.problem_options if state else None, problem_options)
        train_set = problem.train_set(problem_options)
        iterations = DEFAULT_ITERATIONS if args.iterations is None else args.iterations
        shown_path = os.path.relpath(state_path)
        if state:
            print(f"Continuando '{run}' da iteração {state.iterations} ({shown_path})")
        else:
            print(f"Treino novo '{run}', salvo a cada bloco de iterações em {shown_path}")
        print("Ctrl+C pausa; rodar o mesmo comando de novo continua.\n")
        state, interrupted = run_pysr_training(
            train_set,
            state_path,
            settings=settings,
            iterations=iterations,
            minutes=minutes,
            problem_options=problem_options,
        )
        if state is None:
            return interrupted

        print(f"\nSalvo: '{run}', {state.iterations} iterações. Hall da fama:")
        print(hall_of_fame(state.regressor).to_string(index=False))
        return interrupted

    def model(self, state: PysrState, train_set: DataSet) -> Model:
        from function_predictor.pysr_core.trainer import trained_model

        return trained_model(state)


PYSR = PysrMethod()
