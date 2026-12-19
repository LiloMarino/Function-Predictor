"""O contrato de um método: jeito de treinar um modelo em qualquer problema."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Protocol

from function_predictor.model import Model
from function_predictor.problem import DataSet, Problem, ProblemOptions


class Method(Protocol):
    name: str  # valor de --method
    summary: str  # o que o método faz, em uma linha

    @property
    def option_names(self) -> tuple[str, ...]:
        """Nomes (dest do argparse) das opções do método: valem só para ele, e ficam None quando não pedidas."""
        ...

    def owns(self, state: Any) -> bool:
        """Se `state` é o estado salvo de um treino deste método."""
        ...

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Registra as opções do método."""
        ...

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
        """Treina `problem` (continuando o estado em `state_path`, se existir), salvando o estado a cada passo.

        Devolve True quando o Ctrl+C interrompeu o treino.
        """
        ...

    def model(self, state: Any, train_set: DataSet) -> Model:
        """O modelo de um treino salvo. `train_set` é o conjunto de treino do problema."""
        ...
