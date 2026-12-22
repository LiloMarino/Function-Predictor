"""Treino do NEAT com o estado salvo a cada geração, para pausar e continuar."""

from __future__ import annotations

import configparser
import random
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import neat
from neat.reporting import BaseReporter

from function_predictor import CONFIG_PATH, PRESETS_DIR
from function_predictor.neat_core.evaluator import evaluate_genome
from function_predictor.neat_core.species import FastSpeciesSet
from function_predictor.neat_core.tuner import (
    BALDWINIAN,
    DEFAULT_WORKERS,
    LAMARCKIAN,
    TUNE_MODES,
    PopulationTuner,
    tuned_genome,
)
from function_predictor.problem import DataSet, ProblemOptions
from function_predictor.run_state import (
    InvalidSettings,
    load_state_file,
    resolve_problem_options,
    save_state_file,
)

# O número de entradas é do problema: ele entra no cfg por cima do arquivo.
INPUTS_KEY = "num_inputs"


def _parse_cfg(path: str | Path) -> configparser.ConfigParser:
    parser = configparser.ConfigParser()
    with open(path, encoding="utf-8") as f:
        parser.read_file(f)
    return parser


def _known_keys(parser: configparser.ConfigParser) -> list[str]:
    return sorted({option for name in parser.sections() for option in parser.options(name)})


def load_config(
    config_path: str | Path = CONFIG_PATH,
    overrides: Mapping[str, str] | None = None,
) -> neat.Config:
    """Lê o cfg; `overrides` troca o valor de chaves (nome sem seção) antes do neat-python ler."""
    if not overrides:
        return _read_config(config_path)

    parser = _parse_cfg(config_path)
    for key, value in overrides.items():
        sections = [name for name in parser.sections() if parser.has_option(name, key)]
        if not sections:
            raise InvalidSettings(
                f"A chave '{key}' não existe no cfg. Chaves válidas: {', '.join(_known_keys(parser))}."
            )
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


def build_config(
    phase: TrainingPhase,
    num_inputs: int,
    config_path: str | Path = CONFIG_PATH,
) -> neat.Config:
    """O cfg da fase: o arquivo base, o preset, as sobreposições de `--set` e as entradas do problema, nessa ordem."""
    return load_config(
        config_path,
        {**dict(phase.preset_values), **dict(phase.settings.overrides), INPUTS_KEY: str(num_inputs)},
    )


def _read_config(config_path: str | Path) -> neat.Config:
    config = neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        str(config_path),
    )
    # O cfg segue com a seção [DefaultSpeciesSet], que o neat-python acha pelo
    # nome da classe; a população nasce com a especiação em lote, que lê as
    # mesmas chaves e chega às mesmas espécies.
    config.species_set_type = FastSpeciesSet
    return config


def preset_names(presets_dir: Path = PRESETS_DIR) -> list[str]:
    return sorted(path.stem for path in presets_dir.glob("*.cfg"))


def preset_description(name: str, presets_dir: Path = PRESETS_DIR) -> str:
    """A primeira linha do arquivo do preset, que é o comentário que o descreve."""
    with open(presets_dir / f"{name}.cfg", encoding="utf-8") as f:
        return f.readline().lstrip("#").strip()


def read_preset(
    name: str,
    presets_dir: Path = PRESETS_DIR,
    config_path: str | Path = CONFIG_PATH,
) -> tuple[tuple[str, str], ...]:
    """As chaves do preset como pares (chave, valor), ordenados por chave.

    O preset só traz chaves que existem no cfg base; `num_inputs` é do problema.
    """
    path = presets_dir / f"{name}.cfg"
    if not path.is_file():
        raise InvalidSettings(f"O preset '{name}' não existe. Presets: {', '.join(preset_names(presets_dir))}.")
    try:
        preset = _parse_cfg(path)
    except configparser.Error as error:
        raise InvalidSettings(f"O preset '{name}' não é um cfg válido: {error}") from error
    known = _known_keys(_parse_cfg(config_path))
    values: dict[str, str] = {}
    for section in preset.sections():
        for key, value in preset.items(section):
            if key == INPUTS_KEY:
                raise InvalidSettings(f"O preset '{name}' traz '{INPUTS_KEY}', que vem do problema.")
            if key not in known:
                raise InvalidSettings(
                    f"O preset '{name}' tem a chave '{key}', que não existe no cfg. "
                    f"Chaves válidas: {', '.join(known)}."
                )
            values[key] = value
    return tuple(sorted(values.items()))


@dataclass(frozen=True, slots=True)
class TrainingSettings:
    """O que muda o resultado do treino além do cfg, dentro de uma fase.

    `overrides` são as chaves do cfg sobrepostas por `--set`, ordenadas por chave.
    """

    tune_steps: int = 0
    tune_mode: str = LAMARCKIAN
    overrides: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class TrainingPhase:
    """Um trecho do treino com os mesmos valores, da geração `start_generation` até a próxima fase.

    `preset_values` é a cópia das chaves do preset lidas quando a fase abriu: a
    fase aplica essa cópia, e o arquivo do preset pode mudar depois sem afetá-la.
    """

    start_generation: int = 0
    preset: str | None = None
    preset_values: tuple[tuple[str, str], ...] = ()
    settings: TrainingSettings = field(default_factory=TrainingSettings)


def resolve_phase(
    state: TrainingState | None,
    preset: str | None = None,
    tune_steps: int | None = None,
    tune_mode: str | None = None,
    overrides: Mapping[str, str] | None = None,
    seed: int | None = None,
    new_phase: bool | None = None,
) -> TrainingPhase:
    """A fase em que o comando roda: junta o pedido (None = não pedido) com o gravado no treino.

    Treino novo parte do padrão. Continuar herda da fase atual o que o comando
    não pede, e um valor pedido diferente do gravado levanta InvalidSettings
    mostrando os dois. Com `new_phase`, abre uma fase na geração atual que vale
    só com o que o comando pede (a sobreposição `seed` continua).
    `seed` é a sobreposição `seed` do cfg.
    """
    if new_phase and state is None:
        raise InvalidSettings("--new-phase só vale ao continuar um treino.")
    if INPUTS_KEY in (overrides or {}):
        raise InvalidSettings(f"A chave '{INPUTS_KEY}' vem do problema e não aceita --set.")
    last = state.phases[-1] if state else None
    if state is not None and last is not None and new_phase:
        seed_pair = tuple(pair for pair in last.settings.overrides if pair[0] == "seed")
        inherited = TrainingPhase(state.generation, settings=TrainingSettings(overrides=seed_pair))
    else:
        inherited = last or TrainingPhase()

    asked_overrides = dict(overrides or {})
    if seed is not None:
        if "seed" in asked_overrides and not _same_seed(asked_overrides["seed"], seed):
            raise InvalidSettings(
                f"--seed {seed} e --set seed={asked_overrides['seed']} pedem sementes diferentes."
            )
        asked_overrides["seed"] = str(seed)
    # Um `--set` pedido substitui os gravados, e a semente, que é do treino, continua.
    kept = dict(inherited.settings.overrides)
    kept_seed = {key: value for key, value in kept.items() if key == "seed"}
    merged = {**(kept_seed if overrides else kept), **asked_overrides}
    if new_phase and merged.get("seed") != kept.get("seed"):
        raise InvalidSettings(
            "A semente é do treino: --new-phase continua com a gravada, e --seed ou --set seed não a trocam."
        )

    if preset is None:
        preset_name, preset_values = inherited.preset, inherited.preset_values
    else:
        preset_name, preset_values = preset, read_preset(preset)
    asked = TrainingPhase(
        inherited.start_generation,
        preset_name,
        preset_values,
        TrainingSettings(
            tune_steps=inherited.settings.tune_steps if tune_steps is None else tune_steps,
            tune_mode=inherited.settings.tune_mode if tune_mode is None else tune_mode,
            overrides=tuple(sorted(merged.items())),
        ),
    )
    if asked.settings.tune_steps < 0:
        raise InvalidSettings("--tune-steps precisa ser 0 ou mais.")
    if asked.settings.tune_mode not in TUNE_MODES:
        raise InvalidSettings(f"--tune-mode precisa ser um destes: {', '.join(TUNE_MODES)}.")
    if asked.settings.tune_steps == 0 and tune_mode is not None:
        raise InvalidSettings("--tune-mode só vale com --tune-steps maior que 0.")
    if state is not None and last is not None and not new_phase:
        check_matches_phase(last, asked, state.generation)
        return last
    return asked


def _same_seed(text: str, seed: int) -> bool:
    try:
        return int(text) == seed
    except ValueError:
        return False


def check_matches_phase(stored: TrainingPhase, asked: TrainingPhase, generation: int) -> None:
    rows = [
        ("--preset", stored.preset, asked.preset),
        ("--tune-steps", stored.settings.tune_steps, asked.settings.tune_steps),
        ("--tune-mode", stored.settings.tune_mode, asked.settings.tune_mode),
        ("--set", dict(stored.settings.overrides), dict(asked.settings.overrides)),
    ]
    if stored.preset == asked.preset:
        rows.insert(
            1,
            (f"valores do preset '{asked.preset}'", dict(stored.preset_values), dict(asked.preset_values)),
        )
    differences = [
        f"  {label}: gravado {recorded!r}, pedido {requested!r}"
        for label, recorded, requested in rows
        if recorded != requested
    ]
    if differences:
        raise InvalidSettings(
            "A fase atual deste treino foi gravada com outros valores; continuar com valores "
            "diferentes misturaria dois treinos:\n"
            + "\n".join(differences)
            + f"\n--new-phase abre uma fase nova a partir da geração {generation}, só com o que o comando pede."
        )


@dataclass(slots=True)
class TrainingState:
    """Tudo o que um treino precisa para continuar exatamente de onde parou.

    `generation` é a próxima geração a avaliar: `population` e `species_set` já
    são os filhos produzidos no fim da geração anterior. `phases` guarda os
    valores de cada trecho do treino, e os em vigor são os da última fase.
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
    # uma fase só (sem preset, sem afinação, sem `--set`), sem opções do problema e com tempo zero.
    phases: list[TrainingPhase] = field(default_factory=lambda: [TrainingPhase()])
    elapsed_seconds: float = 0.0
    problem_options: ProblemOptions = ()

    @property
    def settings(self) -> TrainingSettings:
        return self.phases[-1].settings

    def __setstate__(self, state: tuple[None, dict[str, Any]]) -> None:
        # O estado salvo antes das fases guardava `settings`: ele vira a fase única,
        # aberta na geração 0, sem preset.
        _, values = state
        legacy_settings = values.pop("settings", None)
        for name, value in values.items():
            setattr(self, name, value)
        if legacy_settings is not None and "phases" not in values:
            self.phases = [TrainingPhase(settings=legacy_settings)]


def save_state(state: TrainingState, path: Path) -> None:
    save_state_file(state, path)


def load_state(path: str | Path) -> TrainingState:
    return load_state_file(path)


def scored_genome(
    state: TrainingState, genome: neat.DefaultGenome, train_set: DataSet
) -> neat.DefaultGenome:
    """A rede que recebeu o fitness, a partir do genoma salvo.

    Num treino baldwiniano o genoma guarda os pesos de antes da afinação, e a rede
    pontuada é a que os mesmos passos de Adam dão sobre o conjunto de treino.
    """
    settings = state.settings
    if settings.tune_steps > 0 and settings.tune_mode == BALDWINIAN:
        return tuned_genome(genome, state.config, train_set, settings.tune_steps)
    return genome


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
        phases: list[TrainingPhase],
        problem_options: ProblemOptions,
        minutes: float | None,
        elapsed_before: float,
    ) -> None:
        self.path = path
        self.stats = stats
        self.best_genome = best_genome
        self.patience = patience
        self.phases = phases
        self.problem_options = problem_options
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
                    phases=self.phases,
                    elapsed_seconds=elapsed,
                    problem_options=self.problem_options,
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
    # Um treino salvo antes da especiação em lote guarda o DefaultSpeciesSet do
    # neat-python; o FastSpeciesSet tem o mesmo estado e chega às mesmas espécies.
    if type(state.species_set) is neat.DefaultSpeciesSet:
        state.species_set.__class__ = FastSpeciesSet
    population = neat.Population(config, (state.population, state.species_set, state.generation))
    # O species_set vem do pickle com a config de espécies de quem o salvou; a
    # especiação lê a da fase em curso (compatibility_threshold).
    population.species.species_set_config = config.species_set_config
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
    species_indexer = population.species.indexer
    if species_indexer is not None:
        # O mesmo vale para o contador de espécies: salvar o species_set consome
        # um número (o __getstate__ do neat-python chama next), e a retomada pula
        # esse número para as espécies novas terem os ids do treino direto.
        next(species_indexer)
    population.best_genome = state.best_genome
    # O construtor da Population semeia o `random` com o seed do cfg; o estado
    # salvo é restaurado depois dele para a sequência de sorteios continuar.
    random.setstate(state.random_state)
    return population


def run_training(
    train_set: DataSet,
    state_path: str | Path,
    config_path: str | Path = CONFIG_PATH,
    n_generations: int | None = None,
    patience: int | None = None,
    minutes: float | None = None,
    phase: TrainingPhase | None = None,
    problem_options: ProblemOptions = (),
    workers: int = DEFAULT_WORKERS,
) -> tuple[TrainingState | None, bool]:
    """Treina em `train_set` a partir do estado em `state_path`, ou do zero se ele não existir.

    Roda `n_generations` gerações, ou até o fitness_threshold do cfg com None.
    Com `patience`, para antes quando o melhor genoma passa `patience` gerações
    sem melhorar, e com `minutes`, quando o treino soma esse tempo de relógio;
    as duas contas incluem as sessões anteriores.
    `phase` é a fase em que o treino roda (preset, afinação e sobreposições do
    cfg): None usa a última gravada no estado, ou o padrão num treino novo. Uma
    fase diferente da última, aberta na geração atual, entra na lista de fases.
    `problem_options` são as opções do problema que gerou `train_set`: o estado
    as grava, e vazio mantém as gravadas. `workers` é quantos processos afinam
    os genomas; o resultado é o mesmo com qualquer número.
    O Ctrl+C encerra o treino mantendo a última geração completa. O cfg base vale
    sempre na versão atual do arquivo, inclusive ao continuar um treino; o preset
    vale na cópia gravada na fase.
    Retorna o estado salvo (ou None se nenhuma geração terminou) e se o Ctrl+C interrompeu o treino.
    """
    state_path = Path(state_path)
    state = load_state(state_path) if state_path.exists() else None
    if state is None:
        phase = phase or TrainingPhase()
        phases = [phase]
    elif phase is None or phase == state.phases[-1]:
        phase = state.phases[-1]
        phases = state.phases
    elif phase.start_generation == state.generation:
        phases = [*state.phases, phase]
    else:
        raise InvalidSettings(
            f"A fase pedida abre na geração {phase.start_generation}, mas o treino está na {state.generation}."
        )
    settings = phase.settings
    problem_options = resolve_problem_options(state.problem_options if state else None, problem_options)
    config = build_config(phase, train_set.inputs.shape[1], config_path)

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
                return state, False
        if minutes is not None and elapsed_before >= minutes * 60:
            print(
                f"O treino já somou {elapsed_before / 60:.2f} minutos "
                f"(limite {minutes:g}): nada a treinar."
            )
            return state, False
    else:
        population = neat.Population(config)
        stats, best_genome, elapsed_before = neat.StatisticsReporter(), None, 0.0

    population.add_reporter(neat.StdOutReporter(True))
    population.add_reporter(stats)
    population.add_reporter(
        _StateSaver(
            state_path, stats, best_genome, patience, phases, problem_options, minutes, elapsed_before
        )
    )

    # O NEAT puro avalia no processo principal: com o avaliador vetorizado, um
    # genoma custa décimos de milissegundo, menos que despachá-lo a outro processo.
    # A afinação custa dezenas de milissegundos por genoma e se divide entre processos.
    tuner = (
        PopulationTuner(config, train_set, settings.tune_steps, settings.tune_mode, workers)
        if settings.tune_steps > 0
        else None
    )

    def evaluate_population(genomes: list[tuple[int, neat.DefaultGenome]], config: neat.Config) -> None:
        if tuner is None:
            fitnesses = [evaluate_genome(genome, config, train_set) for _, genome in genomes]
        else:
            fitnesses = tuner.fitnesses([genome for _, genome in genomes])
        for (_, genome), fitness in zip(genomes, fitnesses, strict=True):
            # O neat-python inicia `fitness = None` sem anotação, e o pyright infere o tipo None.
            genome.fitness = fitness  # pyright: ignore[reportAttributeAccessIssue]

    interrupted = False
    try:
        population.run(evaluate_population, n_generations)
    except KeyboardInterrupt:
        interrupted = True
        print("\nTreino pausado. A geração em andamento foi descartada.")
    except TrainingStalled:
        print(
            f"\nTreino parado: o melhor genoma não melhora desde a geração "
            f"{last_improvement(stats)} (paciência {patience})."
        )
    except TimeLimitReached:
        print(f"\nTreino parado: o limite de {minutes:g} minutos de relógio foi atingido.")
    finally:
        if tuner is not None:
            tuner.close()

    return (load_state(state_path) if state_path.exists() else None), interrupted

