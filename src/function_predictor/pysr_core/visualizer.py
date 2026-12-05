"""Resumos de um treino PySR para os notebooks."""

from __future__ import annotations

from function_predictor.pysr_core.state import PysrState
from function_predictor.pysr_core.trainer import hall_of_fame


def print_run_summary(state: PysrState) -> None:
    """Quantas iterações, o modo de execução e a semente."""
    mode = "paralelo (sem reprodutibilidade)" if state.settings.parallel else f"determinístico, semente {state.settings.seed}"
    print(f"{state.iterations} iterações em {state.elapsed_seconds / 60:.1f} minutos; modo {mode}")


def print_hall_of_fame(state: PysrState) -> None:
    """Uma linha por tamanho de expressão: a de menor erro entre as desse tamanho."""
    print(hall_of_fame(state.regressor).to_string(index=False))
