"""Treino da busca simbólica (PySR), com o estado salvo a cada bloco de iterações.

O PySR evolui populações de expressões (árvores de operações sobre as entradas e
constantes) e guarda, para cada tamanho de expressão, a de menor erro: o hall da
fama. A busca anda em blocos de BLOCK_ITERATIONS iterações pelo `warm_start` do
próprio PySR, que continua as populações do bloco anterior. O estado salvo traz o
regressor com o estado da busca do Julia, então pausar e continuar dá a mesma
busca que rodar direto (no modo determinístico).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from pysr import PySRRegressor

from function_predictor.problem import DataSet, ProblemOptions
from function_predictor.pysr_core.state import (
    BINARY_OPERATORS,
    BLOCK_ITERATIONS,
    UNARY_OPERATORS,
    PysrSettings,
    PysrState,
    resolve_settings,
)
from function_predictor.run_state import load_state_file, resolve_problem_options, save_state_file


def build_regressor(settings: PysrSettings) -> PySRRegressor:
    """O regressor de um treino novo; as pastas de saída entram em `point_to_run_folder`."""
    return PySRRegressor(
        niterations=BLOCK_ITERATIONS,
        binary_operators=BINARY_OPERATORS,
        unary_operators=UNARY_OPERATORS,
        # Modo padrão: um núcleo e a semente do treino, a mesma fórmula a cada rodada.
        # Modo paralelo: todos os núcleos do Julia, sem reprodutibilidade.
        parallelism="multithreading" if settings.parallel else "serial",
        deterministic=not settings.parallel,
        random_state=None if settings.parallel else settings.seed,
        # Base arbitrária e expoente só constante ou variável: x^c e x^x entram, torres de potências não.
        constraints={"^": (-1, 1)},
        precision=64,
        warm_start=True,
        progress=False,
        verbosity=0,
    )


def point_to_run_folder(regressor: PySRRegressor, state_path: Path) -> None:
    """Os arquivos do PySR (hall da fama, backups) vão para a pasta do treino, ao lado do estado."""
    folder = state_path.parent
    regressor.set_params(output_directory=str(folder.parent), run_id=folder.name)
    regressor.output_directory_ = str(folder.parent)
    regressor.run_id_ = folder.name


def hall_of_fame(regressor: PySRRegressor) -> pd.DataFrame:
    """Uma linha por tamanho de expressão: complexidade, erro (MSE) e equação, da menor para a maior."""
    equations = regressor.equations_
    # Uma saída só: o PySR guarda um DataFrame (com várias saídas seria uma lista deles).
    assert isinstance(equations, pd.DataFrame)
    return equations.filter(items=["complexity", "loss", "equation"])


@dataclass(frozen=True, slots=True)
class PysrModel:
    """A equação que o PySR escolhe do hall da fama (a seleção padrão dele) como modelo."""

    regressor: PySRRegressor

    def predict(self, inputs: np.ndarray) -> np.ndarray:
        return np.asarray(self.regressor.predict(inputs), dtype=float)


def trained_model(state: PysrState) -> PysrModel:
    # As funções das equações são recompostas a partir do estado do Julia depois de carregar o pickle.
    state.regressor.refresh()
    return PysrModel(state.regressor)


def run_pysr_training(
    train_set: DataSet,
    state_path: str | Path,
    settings: PysrSettings | None = None,
    iterations: int = 0,
    minutes: float | None = None,
    problem_options: ProblemOptions = (),
) -> tuple[PysrState | None, bool]:
    """Treina em `train_set` a partir do estado em `state_path`, ou do zero se ele não existir.

    Roda `iterations` iterações nesta sessão, em blocos de BLOCK_ITERATIONS (o último
    é menor quando `iterations` não é múltiplo), e salva o estado depois de cada bloco.
    Com `minutes`, para depois do bloco em que o treino soma esse tempo de relógio,
    contando as sessões anteriores. O Ctrl+C descarta o bloco em andamento e mantém o
    último salvo. `settings` None usa os gravados no estado, ou o padrão num treino novo.
    Retorna o estado salvo (ou None se nenhum bloco terminou) e se o Ctrl+C interrompeu o treino.
    """
    state_path = Path(state_path)
    state: PysrState | None = load_state_file(state_path) if state_path.exists() else None
    if state is None:
        settings = settings or PysrSettings()
    elif settings is None:
        settings = state.settings
    else:
        resolve_settings(state.settings, settings.parallel, settings.seed)
    problem_options = resolve_problem_options(state.problem_options if state else None, problem_options)

    if state is not None and minutes is not None and state.elapsed_seconds >= minutes * 60:
        print(
            f"O treino já somou {state.elapsed_seconds / 60:.2f} minutos "
            f"(limite {minutes:g}): nada a treinar."
        )
        return state, False

    regressor = state.regressor if state else build_regressor(settings)
    point_to_run_folder(regressor, state_path)
    elapsed_before = state.elapsed_seconds if state else 0.0
    iterations_before = state.iterations if state else 0
    started_at = time.monotonic()
    done = 0
    interrupted = False
    try:
        while done < iterations:
            block = min(BLOCK_ITERATIONS, iterations - done)
            regressor.set_params(niterations=block)
            regressor.fit(train_set.inputs, train_set.targets)
            if regressor.interrupted_:  # pyright: ignore[reportAttributeAccessIssue]
                interrupted = True
                print("\nTreino pausado. O bloco em andamento foi descartado.")
                break
            done += block
            state = PysrState(
                num_inputs=train_set.inputs.shape[1],
                settings=settings,
                iterations=iterations_before + done,
                regressor=regressor,
                elapsed_seconds=elapsed_before + time.monotonic() - started_at,
                problem_options=problem_options,
            )
            save_state_file(state, state_path)
            best = regressor.get_best()
            assert isinstance(best, pd.Series)
            print(
                f"iteração {state.iterations}: melhor equação (complexidade {best['complexity']}, "
                f"MSE {best['loss']:.3g}): {best['equation']}"
            )
            # A parada vem depois do salvamento: o arquivo já guarda este bloco.
            if minutes is not None and state.elapsed_seconds >= minutes * 60:
                print(f"\nTreino parado: o limite de {minutes:g} minutos de relógio foi atingido.")
                break
    except KeyboardInterrupt:
        interrupted = True
        print("\nTreino pausado. O bloco em andamento foi descartado.")

    return (load_state_file(state_path) if state_path.exists() else None), interrupted
