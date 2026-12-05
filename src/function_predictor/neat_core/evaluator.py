"""Avaliação de fitness para o problema "janela → próximo valor".

A rede recebe uma janela de `num_inputs` valores (tamanho definido no neat.cfg)
e prevê o valor seguinte. Cada janela é normalizada pelos próprios valores, e o
alvo vai para a mesma escala: a rede só enxerga o passado.

fitness = 1 / (1 + MSE), entre 0 (péssimo) e 1 (perfeito).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import neat
import neat.activations as act
import neat.aggregations as agg
import numpy as np

from function_predictor.datasets import SequenceSample

_EPS = 1e-8

# Recebe a janela normalizada e devolve a previsão na mesma escala.
WindowPredictor = Callable[[np.ndarray], float]


@dataclass(frozen=True, slots=True)
class WindowSet:
    """Todas as janelas normalizadas de um dataset, com o alvo de cada uma.

    As janelas não dependem do genoma, então são calculadas uma vez por dataset.
    """

    windows: np.ndarray  # (n_janelas, tamanho)
    targets: np.ndarray  # (n_janelas,)


def window_size(config: neat.Config) -> int:
    return config.genome_config.num_inputs


def normalize_window(window: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Z-score da janela. Retorna (janela_normalizada, média, desvio)."""
    mean = float(np.mean(window))
    std = float(np.std(window)) + _EPS
    return (window - mean) / std, mean, std


def build_window_set(sequences: Sequence[SequenceSample], size: int) -> WindowSet:
    windows: list[np.ndarray] = []
    targets: list[float] = []

    for sample in sequences:
        y = sample.y_values
        for i in range(len(y) - size):
            window_norm, mean, std = normalize_window(y[i : i + size])
            windows.append(window_norm)
            targets.append((float(y[i + size]) - mean) / std)

    return WindowSet(
        windows=np.array(windows).reshape(-1, size),
        targets=np.array(targets),
    )


def predictor_mse(predict: WindowPredictor, window_set: WindowSet) -> float:
    """MSE médio de um preditor sobre todas as janelas.

    Rede e linhas de base passam por este mesmo caminho, então os números são
    diretamente comparáveis.
    """
    if len(window_set.targets) == 0:
        return float("inf")

    with np.errstate(over="ignore", invalid="ignore"):
        predictions = np.array([predict(w) for w in window_set.windows])
        return float(np.mean((predictions - window_set.targets) ** 2))


def mse_by_category(
    predictors: dict[str, WindowPredictor],
    sequences: Sequence[SequenceSample],
    size: int,
) -> dict[str, dict[str, float]]:
    """MSE de cada preditor em cada família. A chave "janelas" guarda o tamanho da amostra."""
    table: dict[str, dict[str, float]] = {}
    categories = sorted({s.category for s in sequences})

    for category in [*categories, "todas"]:
        subset = [s for s in sequences if category in ("todas", s.category)]
        window_set = build_window_set(subset, size)
        row = {name: predictor_mse(p, window_set) for name, p in predictors.items()}
        row["janelas"] = float(len(window_set.targets))
        table[category] = row

    return table


def network_predictor(net: neat.nn.FeedForwardNetwork) -> WindowPredictor:
    return lambda window_norm: float(network_predictions(net, window_norm[np.newaxis, :])[0])


# As fórmulas do neat.activations, com cortes e escalas iguais, escritas uma vez
# para qualquer módulo de arrays (`np` na avaliação, `torch` na afinação): ambos
# têm tanh, sin, exp, clip e where com os mesmos nomes.
ArrayModule = ModuleType
ActivationFormula = Callable[[ArrayModule, Any], Any]

VECTOR_ACTIVATIONS: dict[Callable[[float], float], ActivationFormula] = {
    act.identity_activation: lambda xp, z: z,
    act.tanh_activation: lambda xp, z: xp.tanh(xp.clip(2.5 * z, -60.0, 60.0)),
    act.sin_activation: lambda xp, z: xp.sin(xp.clip(5.0 * z, -60.0, 60.0)),
    act.gauss_activation: lambda xp, z: xp.exp(-5.0 * xp.clip(z, -3.4, 3.4) ** 2),
    act.relu_activation: lambda xp, z: xp.where(z > 0.0, z, 0.0),
    act.sigmoid_activation: lambda xp, z: 1.0 / (1.0 + xp.exp(-xp.clip(5.0 * z, -60.0, 60.0))),
    act.clamped_activation: lambda xp, z: xp.clip(z, -1.0, 1.0),
    act.abs_activation: lambda xp, z: xp.abs(z),
}


def network_predictions(net: neat.nn.FeedForwardNetwork, windows: np.ndarray) -> np.ndarray:
    """Saída da rede para todas as janelas de uma vez, uma linha de `windows` por janela.

    Repete o FeedForwardNetwork.activate do neat-python nó a nó, na ordem de
    `node_evals` e somando as entradas na ordem das conexões, então cada previsão
    é a mesma do activate, a menos do último dígito das funções trigonométricas.
    """
    n = windows.shape[0]
    values: dict[int, np.ndarray] = {key: np.zeros(n) for key in net.output_nodes}
    for column, key in enumerate(net.input_nodes):
        values[key] = windows[:, column]

    with np.errstate(over="ignore", invalid="ignore"):
        for node, act_func, agg_func, bias, response, links in net.node_evals:
            if agg_func is agg.sum_aggregation:
                total = np.zeros(n)
                for source, weight in links:
                    total = total + values[source] * weight
            elif agg_func is agg.product_aggregation:
                total = np.ones(n)
                for source, weight in links:
                    total = total * (values[source] * weight)
            else:
                stacked = np.array([values[source] * weight for source, weight in links])
                total = np.array([agg_func(list(column)) for column in stacked.T]) if links else np.full(n, agg_func([]))
            z = bias + response * total
            vector_act = VECTOR_ACTIVATIONS.get(act_func)
            values[node] = vector_act(np, z) if vector_act else np.vectorize(act_func, otypes=[float])(z)

    return values[net.output_nodes[0]]


def mse_to_fitness(mse: float) -> float:
    # Redes que explodem para inf/NaN recebem fitness 0: a ordenação do NEAT
    # precisa de um número finito para cada genoma.
    if not np.isfinite(mse):
        return 0.0
    return 1.0 / (1.0 + mse)


def evaluate_genome(
    genome: neat.DefaultGenome,
    config: neat.Config,
    window_set: WindowSet,
) -> float:
    net = neat.nn.FeedForwardNetwork.create(genome, config)
    predictions = network_predictions(net, window_set.windows)
    with np.errstate(over="ignore", invalid="ignore"):
        return mse_to_fitness(float(np.mean((predictions - window_set.targets) ** 2)))


def predict_sequence(
    predict: WindowPredictor,
    y_known: np.ndarray,
    size: int,
    n_steps: int = 1,
) -> np.ndarray:
    """Prevê n_steps valores além de y_known, realimentando as próprias previsões."""
    if len(y_known) < size:
        raise ValueError(f"y_known precisa ter pelo menos {size} valores")

    history = list(map(float, y_known[-size:]))
    predictions: list[float] = []

    for _ in range(n_steps):
        window_norm, mean, std = normalize_window(np.array(history[-size:]))
        pred = predict(window_norm) * std + mean
        predictions.append(pred)
        history.append(pred)

    return np.array(predictions)


def one_step_errors(predict: WindowPredictor, y: np.ndarray, size: int) -> np.ndarray:
    """Erro absoluto de cada previsão um passo à frente, em desvios-padrão da janela."""
    errors: list[float] = []
    for i in range(len(y) - size):
        window_norm, mean, std = normalize_window(y[i : i + size])
        errors.append(abs(predict(window_norm) - (float(y[i + size]) - mean) / std))
    return np.array(errors)


def linear_window_weights(genome: neat.DefaultGenome, config: neat.Config) -> np.ndarray | None:
    """Pesos equivalentes da rede sobre a janela na escala original, do valor mais antigo ao mais recente.

    Uma rede sem neurônio oculto, com saída identity e agregação sum, prevê
    p = bias + response·Σ wᵢ·zᵢ, com zᵢ = (yᵢ − média)/desvio. Desfazendo a
    normalização: y_previsto = Σ eᵢ·yᵢ + bias·desvio, com
    eᵢ = response·wᵢ + (1 − response·Σw)/n. Os eᵢ somam 1 e se comparam direto
    com os coeficientes das linhas de base. Para outras redes, retorna None.
    """
    gc = config.genome_config
    output_key = gc.output_keys[0]
    output = genome.nodes[output_key]
    has_hidden = any(k not in gc.output_keys for k in genome.nodes)
    if has_hidden or output.activation != "identity" or output.aggregation != "sum":
        return None

    raw = np.zeros(gc.num_inputs)
    for (src, dst), conn in genome.connections.items():
        if conn.enabled and dst == output_key:
            # As entradas têm chaves -1, -2, …, -n, na ordem da janela.
            raw[-src - 1] += output.response * conn.weight
    return raw + (1 - raw.sum()) / gc.num_inputs
