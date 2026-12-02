"""Configuração e execução do treino do NEAT."""

from __future__ import annotations

import os
import pickle
from collections.abc import Sequence
from pathlib import Path

import neat
import numpy as np

from function_predictor import CONFIG_PATH, RUNS_DIR
from function_predictor.datasets import SequenceSample
from function_predictor.neat_core.evaluator import (
    WindowSet,
    build_window_set,
    evaluate_genome,
    window_size,
)

CHECKPOINT_DIR = RUNS_DIR / "checkpoints"
MODELS_DIR = RUNS_DIR / "models"

# Cada processo de avaliação recebe as janelas uma vez, no initializer do pool,
# em vez de recebê-las de novo junto com cada genoma.
_worker_windows = WindowSet(windows=np.empty((0, 0)), targets=np.empty(0))


def _init_worker(window_set: WindowSet) -> None:
    global _worker_windows
    _worker_windows = window_set


def _evaluate_in_worker(genome: neat.DefaultGenome, config: neat.Config) -> float:
    return evaluate_genome(genome, config, _worker_windows)


def load_config(config_path: str | Path = CONFIG_PATH) -> neat.Config:
    return neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        str(config_path),
    )


def restore_checkpoint(
    checkpoint_path: str | Path,
    config: neat.Config | None = None,
) -> neat.Population:
    """Restaura uma população salva. Com `config`, o treino continua com os valores novos."""
    return neat.Checkpointer.restore_checkpoint(str(checkpoint_path), new_config=config)


def add_reporters(
    population: neat.Population,
    checkpoint_dir: str | Path | None = CHECKPOINT_DIR,
    checkpoint_interval: int = 25,
) -> neat.StatisticsReporter:
    """Adiciona console, estatísticas e checkpoints. Retorna o StatisticsReporter."""
    population.add_reporter(neat.StdOutReporter(True))

    stats = neat.StatisticsReporter()
    population.add_reporter(stats)

    if checkpoint_dir is not None:
        os.makedirs(checkpoint_dir, exist_ok=True)
        # O Checkpointer imprime o prefixo a cada checkpoint. Relativo ao diretório
        # de trabalho, o log fica igual em qualquer máquina e o arquivo vai para o
        # mesmo lugar, já que o processo principal salva sem trocar de diretório.
        population.add_reporter(
            neat.Checkpointer(
                generation_interval=checkpoint_interval,
                filename_prefix=os.path.relpath(Path(checkpoint_dir) / "neat-checkpoint-"),
            )
        )

    return stats


def train(
    sequences: Sequence[SequenceSample],
    config_path: str | Path = CONFIG_PATH,
    n_generations: int = 300,
    num_workers: int | None = None,
    checkpoint_dir: str | Path | None = CHECKPOINT_DIR,
    checkpoint_interval: int = 25,
) -> tuple[neat.DefaultGenome, neat.StatisticsReporter, neat.Config]:
    """Roda o NEAT avaliando os genomas em paralelo. Retorna (vencedor, estatísticas, config)."""
    config = load_config(config_path)
    population = neat.Population(config)
    stats = add_reporters(population, checkpoint_dir, checkpoint_interval)
    window_set = build_window_set(sequences, window_size(config))

    with neat.ParallelEvaluator(
        num_workers or os.cpu_count() or 1,
        _evaluate_in_worker,
        initializer=_init_worker,
        initargs=(window_set,),
    ) as evaluator:
        winner = population.run(evaluator.evaluate, n_generations)

    if winner is None:
        raise RuntimeError("o treino terminou sem nenhum genoma avaliado")
    return winner, stats, config


def save_genome(genome: neat.DefaultGenome, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(genome, f)


def load_genome(path: str | Path) -> neat.DefaultGenome:
    with open(path, "rb") as f:
        return pickle.load(f)
