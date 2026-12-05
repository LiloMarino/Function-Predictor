"""Os problemas da grade: cada um entra aqui para ser treinado por qualquer método."""

from __future__ import annotations

from function_predictor.problem import Problem
from function_predictor.problems.fx import FX
from function_predictor.problems.next_value import NEXT_VALUE

PROBLEMS: dict[str, Problem] = {NEXT_VALUE.name: NEXT_VALUE, FX.name: FX}
