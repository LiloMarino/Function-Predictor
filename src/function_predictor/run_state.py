"""Estado salvo de um treino: gravação atômica, leitura e o que vale para qualquer método."""

from __future__ import annotations

import os
import pickle
from dataclasses import MISSING, fields
from pathlib import Path
from typing import Any

from function_predictor import RUNS_DIR
from function_predictor.problem import Problem, ProblemOptions


class InvalidSettings(ValueError):
    """Configuração do treino inválida: opção inexistente ou valor diferente do gravado."""


def run_state_path(problem: Problem, run: str) -> Path:
    return RUNS_DIR / problem.folder / run / "state.pkl"


def save_state_file(state: object, path: Path) -> None:
    # Grava num arquivo ao lado e troca de uma vez: um desligamento no meio da
    # escrita deixa o estado anterior inteiro.
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    with open(tmp_path, "wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_path, path)


def load_state_file(path: str | Path) -> Any:
    with open(path, "rb") as f:
        state = pickle.load(f)
    # O pickle de um dataclass com slots só traz os campos que existiam ao salvar;
    # cada campo ausente assume o padrão declarado.
    for state_field in fields(state):
        if hasattr(state, state_field.name):
            continue
        if state_field.default is not MISSING:
            setattr(state, state_field.name, state_field.default)
        else:
            setattr(state, state_field.name, state_field.default_factory())  # pyright: ignore[reportCallIssue]
    return state


def resolve_problem_options(stored: ProblemOptions | None, asked: ProblemOptions) -> ProblemOptions:
    """Junta o pedido (vazio = não pedido) com o gravado no treino (None = treino novo).

    Um valor pedido diferente do gravado levanta InvalidSettings mostrando os dois.
    """
    if stored is None:
        return asked
    if asked and dict(stored) != dict(asked):
        raise InvalidSettings(
            "Este treino foi gravado com outras opções do problema; continuar com valores "
            f"diferentes misturaria dois treinos:\n  gravado {dict(stored)!r}, pedido {dict(asked)!r}"
        )
    return stored
