"""Lado TensorNEAT do benchmark F3: JAX na GPU, dentro do WSL.

Roda num ambiente Linux com o TensorNEAT e o JAX com CUDA instalados (o JAX
só usa a GPU no Linux). Lê o mesmo .npz do lado neat-python e grava o tempo de
compilação, o tempo de cada geração e o MSE de teste do melhor genoma.

    python benchmarks/tensorneat_bench.py --pop 1000 --seed 1 --generations 100
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from tensorneat.algorithm.neat import NEAT
from tensorneat.common import ACT, AGG
from tensorneat.genome import BiasNode, DefaultConn, DefaultGenome
from tensorneat.genome.operations import DefaultDistance, DefaultMutation
from tensorneat.pipeline import Pipeline
from tensorneat.problem.func_fit import FuncFit

BENCH_DIR = Path(__file__).resolve().parent
DATASET_PATH = BENCH_DIR / "data" / "next_value.npz"
RESULTS_DIR = BENCH_DIR / "results"

# Tetos fixos que o TensorNEAT exige; o neat-python cresce sem limite. Nós e
# conexões começam nos valores padrão do TensorNEAT. Com as vagas de espécie
# cheias, o TensorNEAT põe todo genoma sem espécie na última delas, e o custo de
# cada geração cresce com o teto de espécies: a comparação justa com o neat-python
# usa um teto do tamanho das espécies que ele forma na mesma população.
DEFAULT_MAX_NODES = 50
DEFAULT_MAX_CONNS = 100
DEFAULT_MAX_SPECIES = 400

# As ativações do neat-python, com os mesmos cortes e escalas do neat.activations.
ACT.add_func("neat_tanh", lambda z: jnp.tanh(jnp.clip(2.5 * z, -60.0, 60.0)))
ACT.add_func("neat_sin", lambda z: jnp.sin(jnp.clip(5.0 * z, -60.0, 60.0)))
ACT.add_func("neat_gauss", lambda z: jnp.exp(-5.0 * jnp.clip(z, -3.4, 3.4) ** 2))


class DefaultInitNode(BiasNode):
    """Nó da população inicial com agregação e ativação padrão e bias sorteado, como no neat-python."""

    def new_random_attrs(self, state, randkey):
        bias = jax.random.normal(randkey, ()) * self.bias_init_std + self.bias_init_mean
        bias = jnp.clip(bias, self.bias_lower_bound, self.bias_upper_bound)
        return jnp.array([bias, self.aggregation_default, self.activation_default])


class WindowFit(FuncFit):
    """As janelas de treino do experimento "próximo valor"; fitness = −MSE."""

    def __init__(self, windows: np.ndarray, targets: np.ndarray) -> None:
        super().__init__(error_method="mse")
        self._inputs = jnp.asarray(windows, dtype=jnp.float32)
        self._targets = jnp.asarray(targets, dtype=jnp.float32).reshape(-1, 1)

    @property
    def inputs(self):
        return self._inputs

    @property
    def targets(self):
        return self._targets

    @property
    def input_shape(self):
        return self._inputs.shape

    @property
    def output_shape(self):
        return self._targets.shape


# Espelho do config/neat.cfg, chave a chave onde o TensorNEAT tem equivalente.
def build_algorithm(pop: int, pop_batch_size: int | None, max_nodes: int, max_conns: int, max_species: int) -> NEAT:
    genome = DefaultGenome(
        num_inputs=10,
        num_outputs=1,
        max_nodes=max_nodes,
        max_conns=max_conns,
        init_hidden_layers=(),
        node_gene=DefaultInitNode(
            bias_init_mean=0.0,
            bias_init_std=1.0,
            bias_mutate_power=0.5,
            bias_mutate_rate=0.7,
            bias_replace_rate=0.1,
            bias_lower_bound=-30.0,
            bias_upper_bound=30.0,
            aggregation_options=[AGG.sum, AGG.product],
            aggregation_replace_rate=0.05,
            activation_options=[ACT.identity, ACT.neat_tanh, ACT.neat_sin, ACT.neat_gauss, ACT.relu],
            activation_replace_rate=0.1,
        ),
        conn_gene=DefaultConn(
            weight_init_mean=0.0,
            weight_init_std=1.0,
            weight_mutate_power=0.5,
            weight_mutate_rate=0.8,
            weight_replace_rate=0.1,
            weight_lower_bound=-30.0,
            weight_upper_bound=30.0,
        ),
        mutation=DefaultMutation(conn_add=0.5, conn_delete=0.2, node_add=0.2, node_delete=0.1),
        distance=DefaultDistance(compatibility_disjoint=1.0, compatibility_weight=0.5),
        output_transform=None,
    )
    return NEAT(
        genome=genome,
        pop_size=pop,
        species_size=max_species,
        max_stagnation=30,
        species_elitism=2,
        genome_elitism=2,
        survival_threshold=0.2,
        min_species_size=2,
        compatibility_threshold=2.4,
        species_fitness_func=jnp.max,
        pop_batch_size=pop_batch_size,
    )


def genome_mse(algorithm: NEAT, state, genome, windows: np.ndarray, targets: np.ndarray) -> float:
    transformed = algorithm.transform(state, jax.tree.map(jnp.asarray, genome))
    predict = jax.vmap(algorithm.forward, in_axes=(None, None, 0))(state, transformed, jnp.asarray(windows))
    return float(jnp.mean((predict[:, 0] - jnp.asarray(targets)) ** 2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pop", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--generations", type=int, required=True)
    parser.add_argument("--pop-batch-size", type=int, help="avalia a população em lotes, para caber na memória da GPU")
    parser.add_argument("--max-nodes", type=int, default=DEFAULT_MAX_NODES, help="teto de nós por rede, entradas incluídas")
    parser.add_argument("--max-conns", type=int, default=DEFAULT_MAX_CONNS, help="teto de conexões por rede")
    parser.add_argument("--max-species", type=int, default=DEFAULT_MAX_SPECIES, help="teto de espécies")
    args = parser.parse_args()

    data = np.load(DATASET_PATH)
    algorithm = build_algorithm(args.pop, args.pop_batch_size, args.max_nodes, args.max_conns, args.max_species)
    pipeline = Pipeline(
        algorithm,
        WindowFit(data["train_windows"], data["train_targets"]),
        seed=args.seed,
        generation_limit=args.generations,
    )
    state = pipeline.setup()

    tic = time.perf_counter()
    step = jax.jit(pipeline.step).lower(state).compile()
    compile_seconds = time.perf_counter() - tic

    # O step devolve a população que acabou de ser avaliada junto com as notas
    # dela; o melhor genoma de todas as gerações sai dessa dupla.
    seconds: list[float] = []
    species: list[int] = []
    best_fitness, best_genome = -np.inf, None
    for _ in range(args.generations):
        tic = time.perf_counter()
        state, evaluated_pop, fitnesses = step(state)
        fitnesses = jax.device_get(fitnesses)
        seconds.append(time.perf_counter() - tic)

        species.append(int(jnp.sum(~jnp.isnan(state.species.species_keys))))
        idx = int(np.argmax(fitnesses))
        if fitnesses[idx] > best_fitness:
            best_fitness = float(fitnesses[idx])
            best_genome = jax.device_get((evaluated_pop[0][idx], evaluated_pop[1][idx]))

    nodes, conns = best_genome
    result = {
        "engine": "tensorneat",
        "pop": args.pop,
        "seed": args.seed,
        "generations": args.generations,
        "pop_batch_size": args.pop_batch_size,
        "max_nodes": args.max_nodes,
        "max_conns": args.max_conns,
        "max_species": args.max_species,
        "device": str(jax.devices()[0]),
        "compile_seconds": compile_seconds,
        "seconds_per_generation": seconds,
        "species_per_generation": species,
        "best_train_mse": genome_mse(algorithm, state, best_genome, data["train_windows"], data["train_targets"]),
        "best_test_mse": genome_mse(algorithm, state, best_genome, data["test_windows"], data["test_targets"]),
        "best_nodes": int(np.sum(~np.isnan(nodes[:, 0]))) - 10,
        "best_enabled_conns": int(np.sum(~np.isnan(conns[:, 0]))),
    }

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"tensorneat_nodes{args.max_nodes}_species{args.max_species}_pop{args.pop}_seed{args.seed}.json"
    out.write_text(json.dumps(result, indent=1))
    print(
        f"tensorneat pop {args.pop} seed {args.seed}: compilação {compile_seconds:.1f} s, "
        f"mediana {np.median(seconds):.3f} s/geração, MSE teste {result['best_test_mse']:.5f}"
    )


if __name__ == "__main__":
    main()
