"""Hiperparâmetros, configuração e estado salvo do treino da rede comum (MLP) com poda.

Este módulo não importa o PyTorch: os tensores do estado só carregam o PyTorch
quando o pickle os abre, e o resto do pacote dispensa os segundos de importação.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from function_predictor.problem import ProblemOptions
from function_predictor.run_state import InvalidSettings

if TYPE_CHECKING:
    import torch

# Hiperparâmetros fixos do método.
LEARNING_RATE = 1e-3
BATCH_SIZE = 128
MAX_EPOCHS = 300
PATIENCE = 20
VALIDATION_FRACTION = 0.2
PRUNE_FRACTION = 0.2
TOLERANCE = 1.10
# Uma thread: a soma de cada operação tem sempre a mesma ordem, e pausar e
# continuar dá o mesmo treino que rodar direto.
THREADS = 1

DEFAULT_HIDDEN = (50, 50, 50)
DEFAULT_SEED = 42


@dataclass(frozen=True, slots=True)
class MlpSettings:
    """O que muda o resultado do treino: vale para o treino inteiro, de ponta a ponta."""

    hidden: tuple[int, ...] = DEFAULT_HIDDEN
    prune: bool = True
    seed: int = DEFAULT_SEED


@dataclass(frozen=True, slots=True)
class PruneRound:
    """O que a rodada terminou valendo. `test_mse` (MSE por nome de conjunto) só existe quando o treino recebeu conjuntos de teste."""

    round: int
    live_connections: int
    live_percent: float
    validation_mse: float
    epochs: int
    test_mse: dict[str, float] | None = None


@dataclass(slots=True)
class MlpState:
    """Tudo o que um treino precisa para continuar exatamente de onde parou.

    A rodada 0 treina a rede cheia; cada rodada seguinte poda e retreina. `epoch`
    conta as épocas já feitas na rodada em andamento, e `net` guarda os pesos
    dessa época (o melhor da rodada fica em `best_net`). A poda para quando o MSE
    de validação de uma rodada passa de TOLERANCE vezes o da rodada 0, e
    `pruned_net` é a última rede dentro do limite.
    """

    num_inputs: int
    settings: MlpSettings
    round: int
    epoch: int
    net: dict[str, torch.Tensor]
    optimizer: dict[str, Any]
    masks: list[torch.Tensor]
    best_validation_mse: float
    best_net: dict[str, torch.Tensor]
    stalled: int
    generator_state: torch.Tensor
    full_net: dict[str, torch.Tensor] | None
    pruned_net: dict[str, torch.Tensor] | None
    pruned_round: int
    curve: list[PruneRound]
    finished: bool
    # Treino novo começa com tempo zero e sem opções do problema.
    elapsed_seconds: float = 0.0
    problem_options: ProblemOptions = ()


def resolve_settings(
    stored: MlpSettings | None,
    hidden: tuple[int, ...] | None = None,
    prune: bool | None = None,
    seed: int | None = None,
) -> MlpSettings:
    """Junta o pedido (None = não pedido) com o gravado no treino.

    Treino novo parte do padrão. Treino existente mantém o que gravou, e um valor
    pedido diferente do gravado levanta InvalidSettings mostrando os dois.
    """
    base = stored or MlpSettings()
    asked = MlpSettings(
        hidden=base.hidden if hidden is None else hidden,
        prune=base.prune if prune is None else prune,
        seed=base.seed if seed is None else seed,
    )
    if not asked.hidden or any(size < 1 for size in asked.hidden):
        raise InvalidSettings("--hidden precisa de tamanhos inteiros positivos, ex.: 50,50,50.")
    if stored is not None:
        differences = [
            f"  {label}: gravado {recorded!r}, pedido {requested!r}"
            for label, recorded, requested in (
                ("--hidden", stored.hidden, asked.hidden),
                ("--prune", stored.prune, asked.prune),
                ("--seed", stored.seed, asked.seed),
            )
            if recorded != requested
        ]
        if differences:
            raise InvalidSettings(
                "Este treino foi gravado com outros valores; continuar com valores diferentes "
                "misturaria dois treinos:\n" + "\n".join(differences)
            )
    return asked
