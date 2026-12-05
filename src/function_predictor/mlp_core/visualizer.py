"""Gráfico da poda da rede comum: o que cada rodada deixou vivo e o erro dela."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator

from function_predictor.mlp_core.state import TOLERANCE, MlpState


def plot_prune_curve(state: MlpState, ax: Axes | None = None) -> Axes:
    """Pesos vivos (%) e MSE de validação de cada rodada da poda; a rodada 0 é a rede cheia.

    O MSE fica em escala log: cada marca é 10× menor que a anterior. A linha
    pontilhada é o limite que encerra a poda.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))

    rounds = [r.round for r in state.curve]
    ax.plot(rounds, [r.validation_mse for r in state.curve], "o-", linewidth=2, label="MSE de validação")
    if state.curve:
        ax.axhline(
            TOLERANCE * state.curve[0].validation_mse,
            color="gray",
            linestyle=":",
            label=f"limite ({TOLERANCE:g}× o da rede cheia)",
        )
    ax.set_yscale("log")
    ax.set_xlabel("Rodada de poda")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("MSE de validação (menor é melhor)")
    ax.grid(True, alpha=0.3, which="both")

    live = ax.twinx()
    live.plot(rounds, [r.live_percent for r in state.curve], "s--", color="tab:orange", label="pesos vivos")
    live.set_ylabel("Pesos vivos (%)")
    live.set_ylim(0, 105)

    handles = [*ax.get_legend_handles_labels()[0], *live.get_legend_handles_labels()[0]]
    labels = [*ax.get_legend_handles_labels()[1], *live.get_legend_handles_labels()[1]]
    ax.legend(handles, labels, fontsize=8)
    ax.set_title("Poda da rede: erro e pesos vivos por rodada")
    return ax


def print_run_summary(state: MlpState) -> None:
    """A forma da rede, se a poda estava ligada e a rodada escolhida."""
    print(f"rede {'-'.join(map(str, state.settings.hidden))}, poda {'ligada' if state.settings.prune else 'desligada'}")
    print(f"{len(state.curve)} rodadas; rede escolhida: rodada {state.pruned_round}")


def print_prune_rounds(state: MlpState) -> None:
    for r in state.curve:
        print(
            f"rodada {r.round:>2}: {r.live_connections:>5} pesos vivos ({r.live_percent:5.1f}%), "
            f"MSE de validação {r.validation_mse:.5f}, {r.epochs} épocas"
        )
