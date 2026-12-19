"""Treino da rede comum (MLP) com poda por magnitude, com o estado salvo a cada época.

Uma MLP tanh (saída identity) treina com Adam na CPU, parando quando o MSE de
validação deixa de melhorar. Depois a poda repete: zera a fração PRUNE_FRACTION dos
pesos vivos de menor |w| (um corte global, somando todas as camadas), retreina com
a máscara fixa e segue até o MSE de validação passar de TOLERANCE vezes o da rede
cheia. A rede podada é a última antes disso. A validação separa grupos inteiros do
conjunto de treino.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from function_predictor.mlp_core.state import (
    BATCH_SIZE,
    LEARNING_RATE,
    MAX_EPOCHS,
    PATIENCE,
    PRUNE_FRACTION,
    THREADS,
    TOLERANCE,
    VALIDATION_FRACTION,
    MlpSettings,
    MlpState,
    PruneRound,
    resolve_settings,
)
from function_predictor.problem import DataSet, ProblemOptions
from function_predictor.run_state import load_state_file, resolve_problem_options, save_state_file


def build_network(num_inputs: int, hidden: tuple[int, ...]) -> nn.Sequential:
    sizes = (num_inputs, *hidden)
    layers: list[nn.Module] = []
    for n_in, n_out in zip(sizes[:-1], sizes[1:], strict=True):
        layers += [nn.Linear(n_in, n_out), nn.Tanh()]
    layers.append(nn.Linear(sizes[-1], 1))
    return nn.Sequential(*layers)


def weight_layers(net: nn.Sequential) -> list[nn.Linear]:
    return [m for m in net if isinstance(m, nn.Linear)]


def live_connections(net: nn.Sequential) -> int:
    """Conexão viva é peso diferente de zero; o bias fica de fora."""
    return sum(int((layer.weight != 0).sum()) for layer in weight_layers(net))


def network_outputs(net: nn.Sequential, inputs: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return net(torch.from_numpy(inputs).float()).squeeze(1).double().numpy()


def network_mse(net: nn.Sequential, data: DataSet) -> float:
    return float(np.mean((network_outputs(net, data.inputs) - data.targets) ** 2))


@dataclass(frozen=True, slots=True)
class MlpModel:
    """Uma rede treinada como modelo."""

    net: nn.Sequential

    def predict(self, inputs: np.ndarray) -> np.ndarray:
        return network_outputs(self.net, inputs)


def weights_model(state: MlpState, weights: dict[str, torch.Tensor]) -> MlpModel:
    net = build_network(state.num_inputs, state.settings.hidden)
    net.load_state_dict(weights)
    return MlpModel(net)


def pruned_model(state: MlpState) -> MlpModel:
    """A rede podada; num treino ainda na rodada 0, o melhor peso visto até agora."""
    return weights_model(state, state.pruned_net or state.best_net)


def split_by_group(data: DataSet, seed: int) -> tuple[DataSet, DataSet]:
    """Grupos inteiros vão para a validação: linhas vizinhas de um grupo dividem quase todos os valores."""
    unique_groups = np.unique(data.groups)
    n_validation = round(VALIDATION_FRACTION * len(unique_groups))
    validation_groups = np.random.default_rng(seed).choice(unique_groups, size=n_validation, replace=False)
    is_validation = np.isin(data.groups, validation_groups)
    return (
        DataSet(data.inputs[~is_validation], data.targets[~is_validation], data.groups[~is_validation]),
        DataSet(data.inputs[is_validation], data.targets[is_validation], data.groups[is_validation]),
    )


def prune_smallest(net: nn.Sequential, masks: list[torch.Tensor]) -> None:
    """Zera a fração PRUNE_FRACTION dos pesos vivos de menor |w|, com um único corte global."""
    layers = weight_layers(net)
    alive = torch.cat(
        [layer.weight.detach().abs()[mask.bool()] for layer, mask in zip(layers, masks, strict=True)]
    )
    n_prune = max(1, round(PRUNE_FRACTION * len(alive)))
    cutoff = torch.kthvalue(alive, n_prune).values
    with torch.no_grad():
        for layer, mask in zip(layers, masks, strict=True):
            mask[layer.weight.abs() <= cutoff] = 0.0
            layer.weight.mul_(mask)


def _new_optimizer(net: nn.Sequential) -> torch.optim.Adam:
    return torch.optim.Adam(net.parameters(), lr=LEARNING_RATE)


def _initial_state(
    num_inputs: int, settings: MlpSettings, problem_options: ProblemOptions
) -> MlpState:
    # O sorteio dos pesos iniciais vem do gerador global; o gerador do
    # embaralhamento é próprio e vai no estado.
    torch.manual_seed(settings.seed)
    generator = torch.Generator().manual_seed(settings.seed)
    net = build_network(num_inputs, settings.hidden)
    return MlpState(
        num_inputs=num_inputs,
        settings=settings,
        round=0,
        epoch=0,
        net=net.state_dict(),
        optimizer=_new_optimizer(net).state_dict(),
        masks=[torch.ones_like(layer.weight) for layer in weight_layers(net)],
        best_validation_mse=float("inf"),
        best_net=copy.deepcopy(net.state_dict()),
        stalled=0,
        generator_state=generator.get_state(),
        full_net=None,
        pruned_net=None,
        pruned_round=0,
        curve=[],
        finished=False,
        problem_options=problem_options,
    )


def _train_epoch(
    net: nn.Sequential,
    optimizer: torch.optim.Optimizer,
    masks: list[torch.Tensor],
    inputs: torch.Tensor,
    targets: torch.Tensor,
    generator: torch.Generator,
) -> None:
    """Uma passada pelo treino em lotes embaralhados, com a máscara aplicada a cada passo."""
    order = torch.randperm(len(targets), generator=generator)
    for start in range(0, len(order), BATCH_SIZE):
        batch = order[start : start + BATCH_SIZE]
        optimizer.zero_grad()
        loss = torch.mean((net(inputs[batch]).squeeze(1) - targets[batch]) ** 2)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            for layer, mask in zip(weight_layers(net), masks, strict=True):
                layer.weight.mul_(mask)


def _finish_round(
    state: MlpState,
    net: nn.Sequential,
    validation: DataSet,
    test_sets: dict[str, DataSet] | None,
) -> None:
    """Fecha a rodada: a rede volta ao melhor peso da validação, a rodada entra na curva e a poda decide o próximo passo.

    Quando a poda continua, `net` já sai podada e `state` aponta para a rodada seguinte.
    """
    net.load_state_dict(state.best_net)
    validation_mse = network_mse(net, validation)
    connections = live_connections(net)
    total_connections = sum(mask.numel() for mask in state.masks)
    state.curve.append(
        PruneRound(
            round=state.round,
            live_connections=connections,
            live_percent=100.0 * connections / total_connections,
            validation_mse=validation_mse,
            epochs=state.epoch,
            test_mse=None
            if test_sets is None
            else {name: network_mse(net, data) for name, data in test_sets.items()},
        )
    )

    if state.round == 0:
        state.full_net = copy.deepcopy(net.state_dict())
        state.pruned_net = copy.deepcopy(net.state_dict())
        state.finished = not state.settings.prune
    elif validation_mse > TOLERANCE * state.curve[0].validation_mse:
        state.finished = True
    else:
        state.pruned_net = copy.deepcopy(net.state_dict())
        state.pruned_round = state.round
    if connections <= 1:
        state.finished = True
    if state.finished:
        return

    prune_smallest(net, state.masks)
    state.round += 1
    state.epoch = 0
    state.stalled = 0
    state.best_validation_mse = float("inf")
    state.best_net = copy.deepcopy(net.state_dict())


def run_mlp_training(
    train_set: DataSet,
    state_path: str | Path,
    settings: MlpSettings | None = None,
    minutes: float | None = None,
    problem_options: ProblemOptions = (),
    test_sets: dict[str, DataSet] | None = None,
) -> tuple[MlpState | None, bool]:
    """Treina em `train_set` a partir do estado em `state_path`, ou do zero se ele não existir.

    O estado é salvo a cada época. Com `minutes`, para depois de salvar a época em
    que o treino soma esse tempo de relógio, contando as sessões anteriores. O
    Ctrl+C mantém a última época salva. `settings` None usa os gravados no estado,
    ou o padrão num treino novo. `test_sets` só entram na curva (o `test_mse` de cada
    rodada, por nome de conjunto); a poda decide pela validação.
    Retorna o estado salvo (ou None se nenhuma época terminou) e se o Ctrl+C interrompeu o treino.
    """
    state_path = Path(state_path)
    state: MlpState | None = load_state_file(state_path) if state_path.exists() else None
    if state is None:
        settings = settings or MlpSettings()
    elif settings is None:
        settings = state.settings
    else:
        resolve_settings(state.settings, settings.hidden, settings.prune, settings.seed)
    problem_options = resolve_problem_options(state.problem_options if state else None, problem_options)

    if state is not None:
        if state.finished:
            print("O treino já terminou: nada a treinar.")
            return state, False
        if minutes is not None and state.elapsed_seconds >= minutes * 60:
            print(
                f"O treino já somou {state.elapsed_seconds / 60:.2f} minutos "
                f"(limite {minutes:g}): nada a treinar."
            )
            return state, False
    else:
        state = _initial_state(train_set.inputs.shape[1], settings, problem_options)

    torch.set_num_threads(THREADS)
    fit, validation = split_by_group(train_set, settings.seed)
    inputs = torch.from_numpy(fit.inputs).float()
    targets = torch.from_numpy(fit.targets).float()

    net = build_network(state.num_inputs, settings.hidden)
    net.load_state_dict(state.net)
    optimizer = _new_optimizer(net)
    optimizer.load_state_dict(state.optimizer)
    generator = torch.Generator()
    generator.set_state(state.generator_state)

    elapsed_before = state.elapsed_seconds
    started_at = time.monotonic()
    interrupted = False
    try:
        while not state.finished:
            _train_epoch(net, optimizer, state.masks, inputs, targets, generator)
            validation_mse = network_mse(net, validation)
            state.epoch += 1
            if validation_mse < state.best_validation_mse:
                state.best_validation_mse = validation_mse
                state.best_net = copy.deepcopy(net.state_dict())
                state.stalled = 0
            else:
                state.stalled += 1

            if state.stalled >= PATIENCE or state.epoch >= MAX_EPOCHS:
                _finish_round(state, net, validation, test_sets)
                last = state.curve[-1]
                print(
                    f"rodada {last.round}: {last.live_connections} conexões vivas "
                    f"({last.live_percent:.1f}%), MSE de validação {last.validation_mse:.5f}, "
                    f"{last.epochs} épocas"
                )
                if state.epoch == 0:
                    optimizer = _new_optimizer(net)

            state.net = net.state_dict()
            state.optimizer = optimizer.state_dict()
            state.generator_state = generator.get_state()
            state.elapsed_seconds = elapsed_before + time.monotonic() - started_at
            save_state_file(state, state_path)
            # A parada vem depois do salvamento: o arquivo já guarda esta época.
            if minutes is not None and state.elapsed_seconds >= minutes * 60:
                print(f"\nTreino parado: o limite de {minutes:g} minutos de relógio foi atingido.")
                break
    except KeyboardInterrupt:
        interrupted = True
        print("\nTreino pausado. A época em andamento foi descartada.")

    return (load_state_file(state_path) if state_path.exists() else None), interrupted
