"""Os métodos da grade: cada um treina qualquer problema e carrega o treino salvo como um modelo."""

from __future__ import annotations

from typing import Any

from function_predictor.methods.base import Method
from function_predictor.methods.mlp_method import MLP
from function_predictor.methods.neat_method import NEAT
from function_predictor.methods.pysr_method import PYSR
from function_predictor.run_state import load_state_file

METHODS: dict[str, Method] = {NEAT.name: NEAT, MLP.name: MLP, PYSR.name: PYSR}


def method_of(state: Any) -> Method:
    """O método que gravou `state`."""
    for method in METHODS.values():
        if method.owns(state):
            return method
    raise ValueError(f"Estado de treino de um método desconhecido: {type(state).__name__}.")


def load_run(path: str) -> tuple[Method, Any]:
    """O estado salvo em `path` e o método que o gravou."""
    state = load_state_file(path)
    return method_of(state), state
