"""A especiação em lote chega às mesmas espécies que a do neat-python, e a retomada continua igual."""

from __future__ import annotations

import copy
import random
from pathlib import Path

import neat
import numpy as np
import pytest
from neat.reporting import BaseReporter

from function_predictor.neat_core.species import FastSpeciesSet
from function_predictor.neat_core.trainer import (
    TrainingPhase,
    TrainingSettings,
    load_config,
    load_state,
    run_training,
    save_state,
)
from function_predictor.problem import DataSet


def _snapshot(population: neat.Population) -> tuple:
    """Tudo o que a especiação e a reprodução produzem, em ordem: genes, fitness e membros de cada espécie."""
    genomes = [
        (
            key,
            genome.fitness,
            [(k, n.bias, n.response, n.activation, n.aggregation) for k, n in genome.nodes.items()],
            [(k, c.weight, c.enabled) for k, c in genome.connections.items()],
        )
        for key, genome in sorted(population.population.items())
    ]
    species = [
        (sid, s.representative.key, list(s.members), s.created)
        for sid, s in sorted(population.species.species.items())
    ]
    return genomes, species, dict(population.species.genome_to_species)


class _InfoLines(BaseReporter):
    def __init__(self) -> None:
        self.lines: list[str] = []

    def info(self, msg: str) -> None:
        self.lines.append(msg)


def _fitness(genomes, config) -> None:
    # Um fitness barato e determinístico, que depende dos pesos e da forma da rede.
    for _, genome in genomes:
        weights = sum(abs(c.weight) for c in genome.connections.values())
        biases = sum(n.bias for n in genome.nodes.values())
        genome.fitness = -abs(weights - 7.0) - 0.1 * abs(biases) - 0.01 * len(genome.connections)


def _evolve(species_type: type, threshold: str, generations: int) -> tuple[list[tuple], list[str]]:
    config = load_config(
        overrides={
            "pop_size": "200",
            "compatibility_threshold": threshold,
            "no_fitness_termination": "True",
            "node_add_prob": "0.5",
            "conn_add_prob": "0.5",
        }
    )
    config.species_set_type = species_type
    evolving = neat.Population(config)
    random.seed(7)
    info = _InfoLines()
    evolving.add_reporter(info)
    snapshots = []

    class _Snap(BaseReporter):
        def end_generation(self, config, population, species_set) -> None:
            snapshots.append(_snapshot(evolving))

    evolving.add_reporter(_Snap())
    evolving.run(_fitness, generations)
    return snapshots, info.lines


@pytest.mark.parametrize("threshold", ["1.2", "2.4"])
def test_same_species_and_population_as_neat_python(threshold: str) -> None:
    # Com o limiar baixo, a população se parte em dezenas de espécies e os
    # elites, que seguem na geração seguinte, voltam como representantes.
    expected, expected_lines = _evolve(neat.DefaultSpeciesSet, threshold, 6)
    got, got_lines = _evolve(FastSpeciesSet, threshold, 6)
    assert got == expected
    assert got_lines == expected_lines


def test_respeciating_with_representatives_in_the_population() -> None:
    # Especiar de novo a mesma população: todo representante está nela, e as
    # comparações voltam pelo cache no sentido em que foram calculadas.
    config = load_config(overrides={"pop_size": "150", "compatibility_threshold": "0.8"})
    population = neat.Population(config)
    random.seed(3)
    population.run(_fitness, 3)
    results = []
    for species_type in (neat.DefaultSpeciesSet, FastSpeciesSet):
        species_set: neat.DefaultSpeciesSet = copy.deepcopy(population.species)
        species_set.__class__ = species_type
        info = _InfoLines()
        species_set.reporters = info
        species_set.speciate(config, population.population, population.generation)
        members = [(sid, s.representative.key, list(s.members)) for sid, s in sorted(species_set.species.items())]
        results.append((members, info.lines))
    assert results[0] == results[1]
    assert len(results[0][0]) > 10


def _tiny_train_set() -> DataSet:
    rng = np.random.default_rng(0)
    inputs = rng.normal(size=(60, 10))
    targets = inputs @ rng.normal(size=10)
    return DataSet(inputs, targets, np.repeat(np.arange(6), 10))


def test_old_state_continues_like_direct_run(tmp_path: Path) -> None:
    # Um treino salvo com o DefaultSpeciesSet do neat-python continua com a
    # especiação em lote e dá o mesmo treino que rodar direto.
    train_set = _tiny_train_set()
    overrides = (("compatibility_threshold", "1.0"), ("pop_size", "120"))
    phase = TrainingPhase(settings=TrainingSettings(overrides=overrides))
    direct, _ = run_training(train_set, tmp_path / "direct.pkl", n_generations=4, phase=phase, workers=1)

    paused_path = tmp_path / "paused.pkl"
    run_training(train_set, paused_path, n_generations=2, phase=phase, workers=1)
    state = load_state(paused_path)
    assert type(state.species_set) is FastSpeciesSet
    setattr(state.species_set, "__class__", neat.DefaultSpeciesSet)
    save_state(state, paused_path)
    resumed, _ = run_training(train_set, paused_path, n_generations=2, workers=1)

    assert direct is not None and resumed is not None
    assert type(resumed.species_set) is FastSpeciesSet
    a, b = direct.population, resumed.population
    assert sorted(a) == sorted(b)
    for key in a:
        assert a[key].fitness == b[key].fitness
        assert [(k, n.bias, n.response) for k, n in a[key].nodes.items()] == [
            (k, n.bias, n.response) for k, n in b[key].nodes.items()
        ]
        assert [(k, c.weight, c.enabled) for k, c in a[key].connections.items()] == [
            (k, c.weight, c.enabled) for k, c in b[key].connections.items()
        ]
    assert {sid: list(s.members) for sid, s in direct.species_set.species.items()} == {
        sid: list(s.members) for sid, s in resumed.species_set.species.items()
    }
