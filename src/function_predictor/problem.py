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
    """

    inputs: np.ndarray  # (n, k)
    targets: np.ndarray  # (n,)
    groups: np.ndarray  # (n,)


class Problem(Protocol):
    name: str  # valor de --problem
    folder: str  # pasta em runs/

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Registra as opções próprias do problema."""
        ...

    def read_options(self, args: argparse.Namespace) -> ProblemOptions:
        """As opções do problema pedidas na linha de comando; vazio quando nenhuma foi pedida."""
        ...

    def train_set(self, options: ProblemOptions) -> DataSet: ...

    def test_set(self, options: ProblemOptions) -> DataSet:
        """Dados que o treino nunca vê."""
        ...
