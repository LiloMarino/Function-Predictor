"""Pausar e continuar um treino de NEAT dá o mesmo treino que rodar direto, inclusive nos ids das espécies."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from function_predictor.neat_core.trainer import TrainingPhase, TrainingSettings, run_training
from function_predictor.problem import DataSet


def test_resumed_run_keeps_species_ids(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    inputs = rng.normal(size=(60, 10))
    train_set = DataSet(inputs, inputs @ rng.normal(size=10), np.repeat(np.arange(6), 10))
    # Limiar baixo: espécies novas nascem a cada geração, depois da retomada também.
    overrides = (("compatibility_threshold", "1.0"), ("pop_size", "120"))
    phase = TrainingPhase(settings=TrainingSettings(overrides=overrides))

    direct, _ = run_training(train_set, tmp_path / "direct.pkl", n_generations=4, phase=phase, workers=1)
    run_training(train_set, tmp_path / "paused.pkl", n_generations=2, phase=phase, workers=1)
    resumed, _ = run_training(train_set, tmp_path / "paused.pkl", n_generations=2, workers=1)

    assert direct is not None and resumed is not None
    assert {sid: list(s.members) for sid, s in direct.species_set.species.items()} == {
        sid: list(s.members) for sid, s in resumed.species_set.species.items()
    }
