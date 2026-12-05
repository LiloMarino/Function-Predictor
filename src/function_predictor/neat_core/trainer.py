"""Treino do NEAT com o estado salvo a cada geração, para pausar e continuar."""

from __future__ import annotations

import os
import pickle
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import neat
from neat.reporting import BaseReporter

from function_predictor import CONFIG_PATH
from function_predictor.datasets import SequenceSample
from function_predictor.neat_core.evaluator import (
    build_window_set,
    evaluate_genome,
    window_size,
)


def load_config(config_path: str | Path = CONFIG_PATH) -> neat.Config:
    return neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        str(config_path),
    )


@dataclass(slots=True)
class TrainingState:
    """Tudo o que um treino precisa para continuar exatamente de onde parou.

    `generation` é a próxima geração a avaliar: `population` e `species_set` já
    são os filhos produzidos no fim da geração anterior.
    """

    config: neat.Config
    population: dict[int, neat.DefaultGenome]
    species_set: neat.DefaultSpeciesSet
    generation: int
    innovation_tracker: Any
    random_state: Any
    stats: neat.StatisticsReporter
    best_genome: neat.DefaultGenome | None


def save_state(state: TrainingState, path: Path) -> None:
    # Grava num arquivo ao lado e troca de uma vez: um desligamento no meio da
    # escrita deixa o estado anterior inteiro.
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    with open(tmp_path, "wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_path, path)


def load_state(path: str | Path) -> TrainingState:
    with open(path, "rb") as f:
        return pickle.load(f)


def last_improvement(stats: neat.StatisticsReporter) -> int | None:
    """Geração em que o melhor genoma de todas apareceu, ou None antes da primeira.

    O histórico cobre o treino inteiro desde a geração 0, inclusive as sessões
    anteriores, então a posição na lista é o número da geração.
    """
    fitnesses = [genome.fitness for genome in stats.most_fit_genomes]
    if not fitnesses:
        return None
    return fitnesses.index(max(fitnesses))


class TrainingStalled(Exception):
    """O melhor genoma ficou `patience` gerações sem melhorar."""


class _StateSaver(BaseReporter):
    """Salva o TrainingState no fim de cada geração e acompanha o melhor genoma de todas."""

    def __init__(
        self,
        path: Path,
        stats: neat.StatisticsReporter,
        best_genome: neat.DefaultGenome | None,
        patience: int | None,
    ) -> None:
        self.path = path
        self.stats = stats
        self.best_genome = best_genome
        self.patience = patience
        self.generation = 0

    def start_generation(self, generation: int) -> None:
        self.generation = generation

    def post_evaluate(self, config, population, species, best_genome) -> None:
        if self.best_genome is None or best_genome.fitness > self.best_genome.fitness:
            self.best_genome = best_genome

    def end_generation(self, config, population, species_set) -> None:
        # O species_set aponta para os reporters desta sessão (console, este
        # saver). Eles ficam fora do arquivo: a próxima sessão liga os seus.
        reporters = species_set.reporters
        species_set.reporters = None
        try:
            save_state(
                TrainingState(
                    config=config,
                    population=population,
                    species_set=species_set,
                    generation=self.generation + 1,
                    innovation_tracker=config.genome_config.innovation_tracker,
                    random_state=random.getstate(),
                    stats=self.stats,
                    best_genome=self.best_genome,
                ),
                self.path,
            )
        finally:
            species_set.reporters = reporters
        # A parada vem depois do salvamento: o arquivo já guarda esta geração.
        if self.patience is not None:
            improved_at = last_improvement(self.stats)
            if improved_at is not None and self.generation - improved_at >= self.patience:
                raise TrainingStalled


def _restore_population(state: TrainingState, config: neat.Config) -> neat.Population:
    population = neat.Population(config, (state.population, state.species_set, state.generation))
    # Os contadores de inovação e de neurônios continuam da sessão anterior: a
    # config lida do cfg nasce zerada, e um número repetido colide com os genes
    # que a população já tem.
    population.reproduction.innovation_tracker = state.innovation_tracker
    config.genome_config.innovation_tracker = state.innovation_tracker
    node_indexer = state.config.genome_config.node_indexer
    if node_indexer is not None:
        # Salvar a config consome um número do contador da sessão em andamento (o
        # __getstate__ do neat-python chama next). A retomada pula esse mesmo
        # número, e assim pausar e continuar dá o mesmo treino que rodar direto.
        next(node_indexer)
    config.genome_config.node_indexer = node_indexer
    population.best_genome = state.best_genome
    # O construtor da Population semeia o `random` com o seed do cfg; o estado
    # salvo é restaurado depois dele para a sequência de sorteios continuar.
    random.setstate(state.random_state)
    return population


def run_training(
    sequences: Sequence[SequenceSample],
    state_path: str | Path,
    config_path: str | Path = CONFIG_PATH,
    n_generations: int | None = None,
    patience: int | None = None,
) -> TrainingState | None:
    """Treina a partir do estado em `state_path`, ou do zero se ele não existir.

    Roda `n_generations` gerações, ou até o fitness_threshold do cfg com None.
    Com `patience`, para antes quando o melhor genoma passa `patience` gerações
    sem melhorar, contando também as sessões anteriores.
    O Ctrl+C encerra o treino mantendo a última geração completa. O cfg vale
    sempre na versão atual do arquivo, inclusive ao continuar um treino.
    Retorna o estado salvo, ou None se nenhuma geração terminou.
    """
    state_path = Path(state_path)
    config = load_config(config_path)

    if state_path.exists():
        state = load_state(state_path)
        population = _restore_population(state, config)
        stats, best_genome = state.stats, state.best_genome
        improved_at = last_improvement(stats)
        if patience is not None and improved_at is not None:
            stalled_for = state.generation - 1 - improved_at
            if stalled_for >= patience:
                print(
                    f"O melhor genoma não melhora desde a geração {improved_at} "
                    f"({stalled_for} gerações, paciência {patience}): nada a treinar."
                )
                return state
    else:
        population = neat.Population(config)
        stats, best_genome = neat.StatisticsReporter(), None

    population.add_reporter(neat.StdOutReporter(True))
    population.add_reporter(stats)
    population.add_reporter(_StateSaver(state_path, stats, best_genome, patience))

    window_set = build_window_set(sequences, window_size(config))

    # A avaliação roda no processo principal: com o avaliador vetorizado, um
    # genoma custa décimos de milissegundo, menos que despachá-lo a outro processo.
    def evaluate_population(genomes: list[tuple[int, neat.DefaultGenome]], config: neat.Config) -> None:
        for _, genome in genomes:
            # O neat-python inicia `fitness = None` sem anotação, e o pyright infere o tipo None.
            genome.fitness = evaluate_genome(genome, config, window_set)  # pyright: ignore[reportAttributeAccessIssue]

    try:
        population.run(evaluate_population, n_generations)
    except KeyboardInterrupt:
        print("\nTreino pausado. A geração em andamento foi descartada.")
    except TrainingStalled:
        print(
            f"\nTreino parado: o melhor genoma não melhora desde a geração "
            f"{last_improvement(stats)} (paciência {patience})."
        )

    return load_state(state_path) if state_path.exists() else None
