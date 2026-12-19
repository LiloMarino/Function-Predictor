"""O que todo problema e todo método compartilham: o conjunto de dados e o contrato do problema.

Um problema é um conjunto de dados com o próprio jeito de medir o erro; um método
é um jeito de treinar um modelo nesses dados. Qualquer método treina em qualquer
problema porque os dois só se encontram aqui.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Protocol

import numpy as np

# Opções do problema gravadas no treino (chave, valor), ordenadas por chave.
ProblemOptions = tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class DataSet:
    """Entradas, alvos e o grupo de cada linha, no espaço em que os modelos aprendem.

    O grupo diz de que sequência (ou curva) veio a linha: linhas do mesmo grupo
    compartilham valores, então uma validação honesta separa grupos inteiros.
    Linhas que não compartilham nada com nenhuma outra são, cada uma, o próprio grupo.
    """

    inputs: np.ndarray  # (n, k)
    targets: np.ndarray  # (n,)
    groups: np.ndarray  # (n,)


class Problem(Protocol):
    name: str  # valor de --problem
    folder: str  # pasta em runs/
    summary: str  # o que o problema pede ao modelo, em uma linha

    @property
    def option_names(self) -> tuple[str, ...]:
        """Nomes (dest do argparse) das opções do problema: valem só para ele, e ficam None quando não pedidas."""
        ...

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Registra as opções próprias do problema."""
        ...

    def read_options(self, args: argparse.Namespace) -> ProblemOptions:
        """As opções do problema pedidas na linha de comando; vazio quando nenhuma foi pedida."""
        ...

    def train_set(self, options: ProblemOptions) -> DataSet: ...

    def test_sets(self, options: ProblemOptions) -> dict[str, DataSet]:
        """Conjuntos que o treino nunca vê, cada um com o nome pelo qual aparece nas tabelas."""
        ...
