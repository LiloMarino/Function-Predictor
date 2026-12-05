"""Configuração e estado salvo do treino da busca simbólica (PySR).

Este módulo não importa o PySR: o regressor do estado só carrega o Julia quando o
pickle o abre, e o resto do pacote dispensa essa espera.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from function_predictor.problem import ProblemOptions
from function_predictor.run_state import InvalidSettings

if TYPE_CHECKING:
    from pysr import PySRRegressor

# Vocabulário da busca: amplo, sem operação que entregue a resposta de uma função específica.
BINARY_OPERATORS = ["+", "-", "*", "/", "^"]
UNARY_OPERATORS = ["sin", "cos", "exp", "log", "sqrt", "abs"]

# A busca anda em blocos de BLOCK_ITERATIONS iterações, e o estado é salvo ao fim de cada um.
BLOCK_ITERATIONS = 10
DEFAULT_ITERATIONS = 100
DEFAULT_SEED = 42


@dataclass(frozen=True, slots=True)
class PysrSettings:
    """O que muda o resultado do treino: vale para o treino inteiro, de ponta a ponta.

    O modo padrão é determinístico num núcleo: a mesma semente dá a mesma fórmula.
    `parallel` usa todos os núcleos e não reproduz o resultado.
    """

    seed: int = DEFAULT_SEED
    parallel: bool = False


@dataclass(slots=True)
class PysrState:
    """Tudo o que um treino precisa para continuar exatamente de onde parou.

    O regressor carrega o estado da busca do Julia (as populações e o hall da fama);
    `iterations` conta as iterações já feitas, sempre em blocos completos.
    """

    num_inputs: int
    settings: PysrSettings
    iterations: int
    regressor: PySRRegressor
    # Treino novo começa com tempo zero e sem opções do problema.
    elapsed_seconds: float = 0.0
    problem_options: ProblemOptions = ()


def resolve_settings(
    stored: PysrSettings | None,
    parallel: bool | None = None,
    seed: int | None = None,
) -> PysrSettings:
    """Junta o pedido (None = não pedido) com o gravado no treino.

    Treino novo parte do padrão. Treino existente mantém o que gravou, e um valor
    pedido diferente do gravado levanta InvalidSettings mostrando os dois.
    """
    base = stored or PysrSettings()
    asked = PysrSettings(
        seed=base.seed if seed is None else seed,
        parallel=base.parallel if parallel is None else parallel,
    )
    if stored is not None:
        differences = [
            f"  {label}: gravado {recorded!r}, pedido {requested!r}"
            for label, recorded, requested in (
                ("--parallel", stored.parallel, asked.parallel),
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
