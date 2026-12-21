"""Afinação por gradiente dos pesos e bias de um genoma, sobre o conjunto de treino.

O grafo do genoma (na ordem de `node_evals` do FeedForwardNetwork) vira uma conta
em PyTorch, e o Adam dá N passos nos pesos das conexões habilitadas e nos bias
dos nós. Dos N+1 conjuntos de pesos vistos, o original incluído, fica o de menor
MSE de treino: afinar nunca piora o genoma.
"""

from __future__ import annotations

import copy
import math
import multiprocessing
import os
import signal
from dataclasses import dataclass
from multiprocessing.pool import Pool
from multiprocessing.queues import Queue

import neat
import neat.aggregations as agg

from function_predictor.neat_core.evaluator import (
    VECTOR_ACTIVATIONS,
    ActivationFormula,
    mse_to_fitness,
)
from function_predictor.problem import DataSet

LEARNING_RATE = 0.01

LAMARCKIAN = "lamarckian"
BALDWINIAN = "baldwinian"
TUNE_MODES = (LAMARCKIAN, BALDWINIAN)

# Um processo por núcleo físico (metade das threads, com hyper-threading): dois
# processos dividindo um núcleo afinam mais devagar que um só.
DEFAULT_WORKERS = max(1, (os.cpu_count() or 2) // 2)

ConnectionKey = tuple[int, int]


@dataclass(frozen=True, slots=True)
class TunedWeights:
    """O melhor conjunto de pesos e bias visto na afinação, com o MSE de treino dele."""

    weights: dict[ConnectionKey, float]
    biases: dict[int, float]
    mse: float


@dataclass(frozen=True, slots=True)
class _NodePlan:
    node: int
    formula: ActivationFormula
    is_sum: bool
    response: float
    sources: list[int]
    links: slice  # posição das conexões do nó no vetor de pesos
    bias_index: int


def _build_plan(net: neat.nn.FeedForwardNetwork) -> list[_NodePlan]:
    plan: list[_NodePlan] = []
    offset = 0
    for index, (node, act_func, agg_func, _bias, response, links) in enumerate(net.node_evals):
        formula = VECTOR_ACTIVATIONS.get(act_func)
        if formula is None:
            raise ValueError(f"A afinação não tem fórmula para a ativação '{getattr(act_func, '__name__', act_func)}' (nó {node}).")
        if agg_func is not agg.sum_aggregation and agg_func is not agg.product_aggregation:
            raise ValueError(f"A afinação não tem fórmula para a agregação '{getattr(agg_func, '__name__', agg_func)}' (nó {node}).")
        plan.append(
            _NodePlan(
                node=node,
                formula=formula,
                is_sum=agg_func is agg.sum_aggregation,
                response=response,
                sources=[source for source, _ in links],
                links=slice(offset, offset + len(links)),
                bias_index=index,
            )
        )
        offset += len(links)
    return plan


def tune_weights(
    genome: neat.DefaultGenome,
    config: neat.Config,
    data: DataSet,
    steps: int,
) -> TunedWeights:
    """Dá `steps` passos de Adam nos pesos e bias e devolve o conjunto de menor MSE de treino.

    Os parâmetros ficam dentro dos limites do cfg depois de cada passo, então o
    conjunto devolvido é uma rede que o genoma pode guardar. Um passo que explode
    para inf/NaN encerra a afinação e nunca é escolhido.
    """
    # O PyTorch carrega só quando um treino afina: o NEAT puro e o notebook
    # dispensam os segundos de importação.
    import torch

    # Uma thread: a soma das linhas tem sempre a mesma ordem, e vários treinos
    # em paralelo (um por núcleo) não disputam os núcleos.
    torch.set_num_threads(1)
    gc = config.genome_config
    net = neat.nn.FeedForwardNetwork.create(genome, config)
    plan = _build_plan(net)
    link_keys = [(source, step.node) for step in plan for source in step.sources]

    weights = torch.tensor([w for *_, links in net.node_evals for _, w in links], dtype=torch.float64)
    biases = torch.tensor([ev[3] for ev in net.node_evals], dtype=torch.float64)
    inputs = torch.as_tensor(data.inputs, dtype=torch.float64)
    targets = torch.as_tensor(data.targets, dtype=torch.float64)
    n_rows = inputs.shape[0]
    output_key = net.output_nodes[0]

    def mean_squared_error() -> torch.Tensor:
        values = {key: torch.zeros(n_rows, dtype=torch.float64) for key in net.output_nodes}
        for column, key in enumerate(net.input_nodes):
            values[key] = inputs[:, column]
        for step in plan:
            if step.sources:
                terms = torch.stack([values[s] for s in step.sources], dim=1) * weights[step.links]
                total = terms.sum(dim=1) if step.is_sum else terms.prod(dim=1)
            else:
                total = (torch.zeros if step.is_sum else torch.ones)(n_rows, dtype=torch.float64)
            z = biases[step.bias_index] + step.response * total
            values[step.node] = step.formula(torch, z)
        return torch.mean((values[output_key] - targets) ** 2)

    best: tuple[torch.Tensor, torch.Tensor] | None = None
    best_mse = math.inf
    if plan:
        weights.requires_grad_(True)
        biases.requires_grad_(True)
        optimizer = torch.optim.Adam([weights, biases], lr=LEARNING_RATE)
        for step_number in range(steps + 1):
            loss = mean_squared_error()
            mse = loss.item()
            if not math.isfinite(mse):
                break
            if mse < best_mse:
                best_mse = mse
                best = (weights.detach().clone(), biases.detach().clone())
            if step_number == steps:
                break
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                weights.clamp_(gc.weight_min_value, gc.weight_max_value)
                biases.clamp_(gc.bias_min_value, gc.bias_max_value)
    else:
        best_mse = mean_squared_error().item()

    if best is None:
        # A rede original já dá inf/NaN e nenhum passo a salvou: o genoma segue como está.
        return TunedWeights(
            weights={key: genome.connections[key].weight for key in link_keys},
            biases={step.node: genome.nodes[step.node].bias for step in plan},
            mse=best_mse,
        )
    best_weights, best_biases = best
    return TunedWeights(
        weights=dict(zip(link_keys, best_weights.tolist())),
        biases={step.node: bias for step, bias in zip(plan, best_biases.tolist())},
        mse=best_mse,
    )


def apply_weights(genome: neat.DefaultGenome, tuned: TunedWeights) -> None:
    for key, weight in tuned.weights.items():
        genome.connections[key].weight = weight
    for node, bias in tuned.biases.items():
        genome.nodes[node].bias = bias


def tuned_genome(
    genome: neat.DefaultGenome,
    config: neat.Config,
    data: DataSet,
    steps: int,
) -> neat.DefaultGenome:
    """Cópia do genoma com os pesos e bias afinados; o original fica intacto."""
    tuned = copy.deepcopy(genome)
    apply_weights(tuned, tune_weights(genome, config, data, steps))
    return tuned


class PopulationTuner:
    """Afina os genomas de cada geração, distribuídos entre `workers` processos.

    Cada genoma é afinado sozinho, numa thread, então o fitness e os pesos saem os
    mesmos com qualquer número de processos. Na lamarckiana os pesos escolhidos
    voltam ao genoma, que os passa adiante aos filhos; na baldwiniana o genoma fica
    como estava e só o fitness reflete a afinação. Com `workers` 1 a afinação roda
    no processo principal.
    """

    def __init__(self, config: neat.Config, data: DataSet, steps: int, mode: str, workers: int) -> None:
        self.config, self.data, self.steps, self.mode, self.workers = config, data, steps, mode, workers
        self._pool: Pool | None = None
        if workers == 1:
            return
        # O cfg, os dados e os passos chegam a cada processo uma vez, por uma fila;
        # cada geração manda só os genomas. A partida do processo leva só a fila: o
        # Windows abre os processos um depois do outro enquanto o que vai na partida
        # passa do buffer do pipe (4 KB), e o cfg com os dados soma ~580 KB.
        context = multiprocessing.get_context("spawn")
        self._payloads = context.Queue()
        for _ in range(workers):
            self._payloads.put((config, data, steps))
        self._pool = context.Pool(workers, initializer=_start_worker, initargs=(self._payloads,))

    def fitnesses(self, genomes: list[neat.DefaultGenome]) -> list[float]:
        if self._pool is None:
            tuned = [tune_weights(genome, self.config, self.data, self.steps) for genome in genomes]
        else:
            chunksize = max(1, len(genomes) // (4 * self.workers))
            pending = self._pool.map_async(_tune_in_worker, genomes, chunksize)
            # A espera em fatias curtas deixa o Ctrl+C chegar ao processo principal.
            while not pending.ready():
                pending.wait(0.1)
            tuned = pending.get()
        if self.mode == LAMARCKIAN:
            for genome, weights in zip(genomes, tuned, strict=True):
                apply_weights(genome, weights)
        return [mse_to_fitness(weights.mse) for weights in tuned]

    def close(self) -> None:
        if self._pool is not None:
            self._pool.terminate()
            self._pool.join()
            self._payloads.cancel_join_thread()
            self._payloads.close()


_worker_task: tuple[neat.Config, DataSet, int] | None = None


def _start_worker(payloads: Queue) -> None:
    global _worker_task
    # O Ctrl+C chega a todos os processos do terminal; quem encerra o pool é o principal.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _worker_task = payloads.get()


def _tune_in_worker(genome: neat.DefaultGenome) -> TunedWeights:
    assert _worker_task is not None
    config, data, steps = _worker_task
    return tune_weights(genome, config, data, steps)
