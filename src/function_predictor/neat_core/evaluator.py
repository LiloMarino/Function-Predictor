"""Avaliação de fitness de um genoma do neat-python sobre um conjunto de dados.

A rede recebe uma linha de entradas por previsão e devolve o alvo dela; o
número de entradas vem do problema (a sobreposição de `num_inputs` do cfg).

fitness = 1 / (1 + MSE), entre 0 (péssimo) e 1 (perfeito).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import neat
import neat.activations as act
import neat.aggregations as agg
import numpy as np

from function_predictor.problem import DataSet


@dataclass(frozen=True, slots=True)
class NetworkModel:
    """Uma rede do neat-python como modelo: `predict` calcula todas as linhas de uma vez."""

    net: neat.nn.FeedForwardNetwork

    def predict(self, inputs: np.ndarray) -> np.ndarray:
        return network_predictions(self.net, inputs)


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


def network_predictions(net: neat.nn.FeedForwardNetwork, inputs: np.ndarray) -> np.ndarray:
    """Saída da rede para todas as linhas de uma vez, uma linha de `inputs` por previsão.

    Repete o FeedForwardNetwork.activate do neat-python nó a nó, na ordem de
    `node_evals` e somando as entradas na ordem das conexões, então cada previsão
    é a mesma do activate, a menos do último dígito das funções trigonométricas.
    """
    n = inputs.shape[0]
    values: dict[int, np.ndarray] = {key: np.zeros(n) for key in net.output_nodes}
    for column, key in enumerate(net.input_nodes):
        values[key] = inputs[:, column]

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
    data: DataSet,
) -> float:
    net = neat.nn.FeedForwardNetwork.create(genome, config)
    predictions = network_predictions(net, data.inputs)
    with np.errstate(over="ignore", invalid="ignore"):
        return mse_to_fitness(float(np.mean((predictions - data.targets) ** 2)))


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
