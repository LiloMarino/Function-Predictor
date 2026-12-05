from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from function_predictor.generators import FunctionDefinition, FunctionInstance, Generator
from function_predictor.generators.exponential import EXPONENTIAL_FUNCTIONS
from function_predictor.generators.logarithmic import LOGARITHMIC_FUNCTIONS
from function_predictor.generators.polynomial import POLYNOMIAL_FUNCTIONS
from function_predictor.generators.trigonometric import TRIGONOMETRIC_FUNCTIONS

ParameterRanges = Mapping[str, Mapping[str, tuple[float, float]]]

ALL_FUNCTIONS: list[FunctionDefinition] = (
    POLYNOMIAL_FUNCTIONS
    + EXPONENTIAL_FUNCTIONS
    + LOGARITHMIC_FUNCTIONS
    + TRIGONOMETRIC_FUNCTIONS
)

# Faixas sorteadas para cada parâmetro. Elas controlam a dificuldade: com x indo
# de 0 a 39, coeficientes altos nos termos de grau maior dominam a sequência.
DEFAULT_PARAM_RANGES: dict[str, dict[str, tuple[float, float]]] = {
    "linear": {"a": (-3.0, 3.0), "b": (-5.0, 5.0)},
    "quadratic": {"a": (-0.5, 0.5), "b": (-3.0, 3.0), "c": (-5.0, 5.0)},
    "cubic": {"a": (-0.1, 0.1), "b": (-0.5, 0.5), "c": (-2.0, 2.0), "d": (-5.0, 5.0)},
    "quartic": {
        "a": (-0.02, 0.02),
        "b": (-0.1, 0.1),
        "c": (-0.5, 0.5),
        "d": (-2.0, 2.0),
        "e": (-5.0, 5.0),
    },
    "exponential": {"a": (-2.0, 2.0), "b": (-0.3, 0.3), "c": (-3.0, 3.0)},
    "logarithmic": {"a": (-3.0, 3.0), "b": (0.5, 2.0), "c": (1.0, 5.0), "d": (-3.0, 3.0)},
    "sine": {"a": (-3.0, 3.0), "b": (0.1, 1.0), "c": (-np.pi, np.pi), "d": (-3.0, 3.0)},
    "cosine": {"a": (-3.0, 3.0), "b": (0.1, 1.0), "c": (-np.pi, np.pi), "d": (-3.0, 3.0)},
}


@dataclass(frozen=True, slots=True)
class SequenceSample:
    function_name: str
    category: str
    params: dict[str, float]
    x_values: np.ndarray
    y_values: np.ndarray


def generate_x_values(
    n_points: int,
    x_start: float = 0.0,
    x_step: float = 1.0,
) -> np.ndarray:
    if n_points <= 0:
        raise ValueError("n_points must be > 0")

    return x_start + x_step * np.arange(n_points, dtype=float)


def generate_sequence(
    generator: Generator,
    x_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    x_values = np.asarray(x_values, dtype=float)

    if x_values.ndim != 1:
        raise ValueError("x_values must be 1D")

    y_values = generator(x_values)
    y_values = np.asarray(y_values, dtype=float)

    if y_values.shape != x_values.shape:
        raise ValueError("generator output must match x_values shape")

    return x_values, y_values


def generate_random_functions(
    definitions: Sequence[FunctionDefinition],
    parameter_ranges_by_function: ParameterRanges,
    n: int,
    rng: np.random.Generator | None = None,
) -> list[FunctionInstance]:
    if n <= 0:
        raise ValueError("n must be > 0")

    if not definitions:
        raise ValueError("definitions must not be empty")

    rng = rng or np.random.default_rng()

    ranges_by_name = _validate_parameter_ranges(
        definitions,
        parameter_ranges_by_function,
    )

    instances: list[FunctionInstance] = []

    for _ in range(n):
        definition = definitions[int(rng.integers(0, len(definitions)))]
        ranges = ranges_by_name[definition.name]

        params: dict[str, float] = {}

        for parameter_name in definition.parameter_names:
            low, high = ranges[parameter_name]

            if high <= low:
                raise ValueError(
                    f"invalid range for "
                    f"{definition.name}.{parameter_name}: ({low}, {high})"
                )

            params[parameter_name] = float(rng.uniform(low, high))

        instances.append(
            FunctionInstance(
                name=definition.name,
                category=definition.category,
                generator=definition.generator(params),
                formula=definition.formula(params),
                params=params,
            )
        )

    return instances


def _validate_parameter_ranges(
    definitions: Sequence[FunctionDefinition],
    parameter_ranges_by_function: ParameterRanges,
) -> dict[str, dict[str, tuple[float, float]]]:
    ranges_by_name: dict[str, dict[str, tuple[float, float]]] = {}

    for definition in definitions:
        if definition.name not in parameter_ranges_by_function:
            raise ValueError(f"missing parameter ranges for {definition.name}")

        ranges = dict(parameter_ranges_by_function[definition.name])

        missing = [
            parameter_name
            for parameter_name in definition.parameter_names
            if parameter_name not in ranges
        ]

        extra = set(ranges) - set(definition.parameter_names)

        if missing or extra:
            details: list[str] = []

            if missing:
                details.append(f"missing {', '.join(missing)}")

            if extra:
                details.append(f"unknown {', '.join(sorted(extra))}")

            raise ValueError(
                f"parameter ranges for {definition.name} are invalid: "
                f"{'; '.join(details)}"
            )

        ranges_by_name[definition.name] = ranges

    return ranges_by_name


def build_sequences(
    functions: Sequence[FunctionInstance],
    x_values: np.ndarray,
) -> list[SequenceSample]:
    if not functions:
        return []

    x_values = np.asarray(x_values, dtype=float)

    if x_values.ndim != 1:
        raise ValueError("x_values must be 1D")

    samples: list[SequenceSample] = []

    for instance in functions:
        _, y_values = generate_sequence(
            generator=instance.generator,
            x_values=x_values,
        )

        samples.append(
            SequenceSample(
                function_name=instance.name,
                category=instance.category,
                params=instance.params,
                x_values=x_values,
                y_values=y_values,
            )
        )

    return samples


def build_balanced_dataset(
    definitions: Sequence[FunctionDefinition],
    parameter_ranges_by_function: ParameterRanges,
    n_per_function: int,
    x_values: np.ndarray,
    rng: np.random.Generator,
) -> list[SequenceSample]:
    """Gera n_per_function sequências de cada função, só com valores finitos."""
    functions: list[FunctionInstance] = []
    for definition in definitions:
        functions.extend(
            generate_random_functions(
                [definition],
                {definition.name: parameter_ranges_by_function[definition.name]},
                n_per_function,
                rng,
            )
        )

    samples = build_sequences(functions, x_values)
    return [s for s in samples if np.isfinite(s.y_values).all()]
