"""Treino do NEAT com o estado salvo a cada geração, para pausar e continuar."""

from __future__ import annotations

import configparser
import os
import pickle
import random
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import MISSING, dataclass, field, fields
from pathlib import Path
from typing import Any

import neat
from neat.reporting import BaseReporter

from function_predictor import CONFIG_PATH
from function_predictor.datasets import SequenceSample
from function_predictor.neat_core.evaluator import (
    WindowSet,
    build_window_set,
    evaluate_genome,
    window_size,
)
from function_predictor.neat_core.tuner import LAMARCKIAN, TUNE_MODES, tune_fitness


class InvalidSettings(ValueError):
    """Configuração do treino inválida: chave de cfg inexistente ou valor diferente do gravado."""


def load_config(
    config_path: str | Path = CONFIG_PATH,
    overrides: Mapping[str, str] | None = None,
) -> neat.Config:
    """Lê o cfg; `overrides` troca o valor de chaves (nome sem seção) antes do neat-python ler."""
    if not overrides:
        return _read_config(config_path)

    parser = configparser.ConfigParser()
    with open(config_path) as f:
        parser.read_file(f)
    for key, value in overrides.items():
        sections = [name for name in parser.sections() if parser.has_option(name, key)]
        if not sections:
            known = sorted({option for name in parser.sections() for option in parser.options(name)})
            raise InvalidSettings(f"A chave '{key}' não existe no cfg. Chaves válidas: {', '.join(known)}.")
        for name in sections:
            parser.set(name, key, value)
    with tempfile.TemporaryDirectory() as folder:
        patched_path = Path(folder) / "neat.cfg"
        with open(patched_path, "w") as f:
            parser.write(f)
        try:
            return _read_config(patched_path)
        except (ValueError, RuntimeError) as error:
            raise InvalidSettings(f"O cfg com as sobreposições não carrega: {error}") from error


def _read_config(config_path: str | Path) -> neat.Config:
    return neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        str(config_path),
    )


@dataclass(frozen=True, slots=True)
class TrainingSettings:
    """O que muda o resultado do treino além do cfg: vale para o treino inteiro, de ponta a ponta.

    `overrides` são as chaves do cfg sobrepostas por `--set`, ordenadas por chave.
    """

    tune_steps: int = 0
    tune_mode: str = LAMARCKIAN
    overrides: tuple[tuple[str, str], ...] = ()


def resolve_settings(
    stored: TrainingSettings | None,
    tune_steps: int | None = None,
    tune_mode: str | None = None,
    overrides: Mapping[str, str] | None = None,
) -> TrainingSettings:
    """Junta o pedido (None = não pedido) com o gravado no treino.

    Treino novo parte do padrão. Treino existente mantém o que gravou, e um valor
    pedido diferente do gravado levanta InvalidSettings mostrando os dois.
    """
    base = stored or TrainingSettings()
    asked = TrainingSettings(
        tune_steps=base.tune_steps if tune_steps is None else tune_steps,
        tune_mode=base.tune_mode if tune_mode is None else tune_mode,
        overrides=base.overrides if not overrides else tuple(sorted(overrides.items())),
    )
    if asked.tune_steps < 0:
        raise InvalidSettings("--tune-steps precisa ser 0 ou mais.")
    if asked.tune_mode not in TUNE_MODES:
        raise InvalidSettings(f"--tune-mode precisa ser um destes: {', '.join(TUNE_MODES)}.")
    if asked.tune_steps == 0 and tune_mode is not None:
        raise InvalidSettings("--tune-mode só vale com --tune-steps maior que 0.")
    if stored is not None:
        check_matches_stored(stored, asked)
    return asked


def check_matches_stored(stored: TrainingSettings, asked: TrainingSettings) -> None:
    differences = [
        f"  {label}: gravado {recorded!r}, pedido {requested!r}"
        for label, recorded, requested in (
            ("--tune-steps", stored.tune_steps, asked.tune_steps),
            ("--tune-mode", stored.tune_mode, asked.tune_mode),
            ("--set", dict(stored.overrides), dict(asked.overrides)),
        )
        if recorded != requested
    ]
    if differences:
        raise InvalidSettings(
            "Este treino foi gravado com outros valores; continuar com valores diferentes "
            "misturaria dois treinos:\n" + "\n".join(differences)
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
    # Os campos abaixo têm padrão: o estado salvo antes deles existirem assume
    # um treino sem afinação, sem `--set` e com tempo zero.
    settings: TrainingSettings = field(default_factory=TrainingSettings)
    elapsed_seconds: float = 0.0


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
        state = pickle.load(f)
    # O pickle de um dataclass com slots só traz os campos que existiam ao salvar;
    # cada campo ausente assume o padrão declarado.
    for state_field in fields(state):
        if hasattr(state, state_field.name):
            continue
        if state_field.default is not MISSING:
            setattr(state, state_field.name, state_field.default)
        else:
            setattr(state, state_field.name, state_field.default_factory())  # pyright: ignore[reportCallIssue]
    return state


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


class TimeLimitReached(Exception):
    """O treino somou `minutes` minutos de relógio, contando as sessões anteriores."""


class _StateSaver(BaseReporter):
    """Salva o TrainingState no fim de cada geração e acompanha o melhor genoma de todas."""

    def __init__(
        self,
        path: Path,
        stats: neat.StatisticsReporter,
        best_genome: neat.DefaultGenome | None,
        patience: int | None,
        settings: TrainingSettings,
        minutes: float | None,
        elapsed_before: float,
    ) -> None:
        self.path = path
        self.stats = stats
        self.best_genome = best_genome
        self.patience = patience
        self.settings = settings
        self.minutes = minutes
        self.elapsed_before = elapsed_before
        self.started_at = time.monotonic()
        self.generation = 0

    def start_generation(self, generation: int) -> None:
        self.generation = generation

    def post_evaluate(self, config, population, species, best_genome) -> None:
        if self.best_genome is None or best_genome.fitness > self.best_genome.fitness:
            self.best_genome = best_genome

    def end_generation(self, config, population, species_set) -> None:
        # O species_set aponta para os reporters desta sessão (console, este
        # saver). Eles ficam fora do arquivo: a próxima sessão liga os seus.
        elapsed = self.elapsed_before + time.monotonic() - self.started_at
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
                    settings=self.settings,
                    elapsed_seconds=elapsed,
                ),
                self.path,
            )
        finally:
            species_set.reporters = reporters
        # As paradas vêm depois do salvamento: o arquivo já guarda esta geração.
        if self.minutes is not None and elapsed >= self.minutes * 60:
            raise TimeLimitReached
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
    minutes: float | None = None,
    settings: TrainingSettings | None = None,
) -> TrainingState | None:
    """Treina a partir do estado em `state_path`, ou do zero se ele não existir.

    Roda `n_generations` gerações, ou até o fitness_threshold do cfg com None.
    Com `patience`, para antes quando o melhor genoma passa `patience` gerações
    sem melhorar, e com `minutes`, quando o treino soma esse tempo de relógio;
    as duas contas incluem as sessões anteriores.
    `settings` são os valores do treino (afinação e sobreposições do cfg): None
    usa os gravados no estado, ou o padrão num treino novo.
    O Ctrl+C encerra o treino mantendo a última geração completa. O cfg vale
    sempre na versão atual do arquivo, inclusive ao continuar um treino.
    Retorna o estado salvo, ou None se nenhuma geração terminou.
    """
    state_path = Path(state_path)
    state = load_state(state_path) if state_path.exists() else None
    if state is None:
        settings = settings or TrainingSettings()
    elif settings is None:
        settings = state.settings
    else:
        check_matches_stored(state.settings, settings)
    config = load_config(config_path, dict(settings.overrides))

    if state is not None:
        population = _restore_population(state, config)
        stats, best_genome, elapsed_before = state.stats, state.best_genome, state.elapsed_seconds
        improved_at = last_improvement(stats)
        if patience is not None and improved_at is not None:
            stalled_for = state.generation - 1 - improved_at
            if stalled_for >= patience:
                print(
                    f"O melhor genoma não melhora desde a geração {improved_at} "
                    f"({stalled_for} gerações, paciência {patience}): nada a treinar."
                )
                return state
        if minutes is not None and elapsed_before >= minutes * 60:
            print(
                f"O treino já somou {elapsed_before / 60:.2f} minutos "
                f"(limite {minutes:g}): nada a treinar."
            )
            return state
    else:
        population = neat.Population(config)
        stats, best_genome, elapsed_before = neat.StatisticsReporter(), None, 0.0

    window_set = build_window_set(sequences, window_size(config))

    population.add_reporter(neat.StdOutReporter(True))
    population.add_reporter(stats)
    population.add_reporter(
        _StateSaver(state_path, stats, best_genome, patience, settings, minutes, elapsed_before)
    )

    # A avaliação roda no processo principal: com o avaliador vetorizado, um
    # genoma custa décimos de milissegundo, menos que despachá-lo a outro processo.
    def evaluate_population(genomes: list[tuple[int, neat.DefaultGenome]], config: neat.Config) -> None:
        for _, genome in genomes:
            # O neat-python inicia `fitness = None` sem anotação, e o pyright infere o tipo None.
            genome.fitness = _fitness(genome, config, window_set, settings)  # pyright: ignore[reportAttributeAccessIssue]

    try:
        population.run(evaluate_population, n_generations)
    except KeyboardInterrupt:
        print("\nTreino pausado. A geração em andamento foi descartada.")
    except TrainingStalled:
        print(
            f"\nTreino parado: o melhor genoma não melhora desde a geração "
            f"{last_improvement(stats)} (paciência {patience})."
        )
    except TimeLimitReached:
        print(f"\nTreino parado: o limite de {minutes:g} minutos de relógio foi atingido.")

    return load_state(state_path) if state_path.exists() else None


def _fitness(
    genome: neat.DefaultGenome,
    config: neat.Config,
    window_set: WindowSet,
    settings: TrainingSettings,
) -> float:
    if settings.tune_steps == 0:
        return evaluate_genome(genome, config, window_set)
    return tune_fitness(genome, config, window_set, settings.tune_steps, settings.tune_mode)
