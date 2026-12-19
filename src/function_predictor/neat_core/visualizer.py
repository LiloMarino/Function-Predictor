"""Visualizações para análise de treino e resultado do NEAT."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import neat

from function_predictor.model import model_mse
from function_predictor.neat_core.evaluator import NetworkModel
from function_predictor.neat_core.trainer import TrainingPhase, TrainingState
from function_predictor.problem import DataSet


# ---------------------------------------------------------------------------
# Gráficos de treino
# ---------------------------------------------------------------------------


def mark_phases(ax: Axes, phases: Sequence[TrainingPhase]) -> None:
    """Rotula o início de cada fase com o nome do preset; as fases seguintes ganham uma linha vertical.

    Um treino de fase única fica sem marcação.
    """
    if len(phases) < 2:
        return
    for phase in phases:
        if phase.start_generation > 0:
            ax.axvline(phase.start_generation, color="black", linestyle=":", linewidth=1)
        ax.annotate(
            phase.preset or "sem preset",
            xy=(phase.start_generation, 1),
            xycoords=("data", "axes fraction"),
            xytext=(3, -3),
            textcoords="offset points",
            va="top",
            fontsize=8,
        )


def plot_mse_history(
    stats: neat.StatisticsReporter,
    config: neat.Config,
    data_sets: dict[str, DataSet],
    baseline_mse: dict[str, float],
    ax: Axes | None = None,
    max_points: int = 200,
    scored_genome: Callable[[neat.DefaultGenome], neat.DefaultGenome] = lambda genome: genome,
    phases: Sequence[TrainingPhase] = (),
) -> Axes:
    """MSE do melhor genoma de cada geração em cada conjunto, com as réguas como linhas de referência.

    Eixo em escala log: cada marca é 10× menor que a anterior. Com muitas
    gerações, avalia só `max_points` delas, espaçadas por igual. `scored_genome`
    dá a rede que recebeu o fitness a partir do genoma salvo; `phases` marca o
    início de cada fase do treino.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))

    genomes = stats.most_fit_genomes
    gens = np.unique(np.linspace(0, len(genomes) - 1, min(max_points, len(genomes))).astype(int))
    nets = [neat.nn.FeedForwardNetwork.create(scored_genome(genomes[g]), config) for g in gens]
    for name, data in data_sets.items():
        mse = [model_mse(NetworkModel(net), data) for net in nets]
        ax.plot(gens, mse, linewidth=2, label=f"rede: {name}")

    for (name, value), color in zip(baseline_mse.items(), ["gray", "orange", "green"]):
        ax.axhline(value, color=color, linestyle="--", linewidth=1, label=name)

    ax.set_yscale("log")
    ax.set_xlabel("Geração")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("MSE (menor é melhor)")
    ax.set_title("Erro do melhor genoma de cada geração")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, which="both")
    mark_phases(ax, phases)
    return ax


def plot_species(
    stats: neat.StatisticsReporter,
    ax: Axes | None = None,
    phases: Sequence[TrainingPhase] = (),
) -> Axes:
    """Tamanho de cada espécie por geração (área empilhada: a altura total é a população)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))

    species_sizes = stats.get_species_sizes()
    if not species_sizes:
        ax.text(0.5, 0.5, "Sem dados de espécies", ha="center", va="center")
        return ax

    n_gens = len(species_sizes)
    n_species = max(len(s) for s in species_sizes)

    # Cada espécie ocupa uma coluna; zero nas gerações em que ela não existe.
    matrix = np.zeros((n_gens, n_species))
    for g, sizes in enumerate(species_sizes):
        for s, count in enumerate(sizes):
            matrix[g, s] = count

    gens = np.arange(n_gens)
    colors = plt.cm.tab20(np.linspace(0, 1, n_species))
    ax.stackplot(gens, matrix.T, colors=colors, alpha=0.8)
    ax.set_xlabel("Geração")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("Indivíduos por espécie")
    ax.set_title("Espécies ao longo do treino")
    ax.grid(True, alpha=0.3, axis="y")
    mark_phases(ax, phases)
    return ax


def plot_complexity(
    stats: neat.StatisticsReporter,
    ax: Axes | None = None,
    phases: Sequence[TrainingPhase] = (),
) -> Axes:
    """Neurônios ocultos e conexões ativas do melhor genoma de cada geração."""
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))

    genomes = stats.most_fit_genomes
    gens = range(len(genomes))
    # A saída também é um nó do genoma; os ocultos são o resto.
    hidden = [len(g.nodes) - 1 for g in genomes]
    connections = [sum(1 for c in g.connections.values() if c.enabled) for g in genomes]

    ax.plot(gens, connections, linewidth=2, label="conexões ativas")
    ax.plot(gens, hidden, linewidth=2, label="neurônios ocultos")
    ax.set_xlabel("Geração")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("Quantidade")
    ax.set_title("Tamanho do melhor genoma")
    ax.legend()
    ax.grid(True, alpha=0.3)
    mark_phases(ax, phases)
    return ax


def plot_species_and_complexity(stats: neat.StatisticsReporter, phases: Sequence[TrainingPhase] = ()) -> Figure:
    """As espécies e o tamanho do melhor genoma, lado a lado, com o início de cada fase."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 4))
    plot_species(stats, ax=ax1, phases=phases)
    plot_complexity(stats, ax=ax2, phases=phases)
    fig.tight_layout()
    return fig


def species_counts_summary(stats: neat.StatisticsReporter) -> str:
    """Quantas espécies havia por geração: mínimo, máximo e a da última geração."""
    counts = [sum(1 for size in sizes if size) for sizes in stats.get_species_sizes()]
    return f"espécies por geração: mín {min(counts)}, máx {max(counts)}, última {counts[-1]}"


def print_run_summary(state: TrainingState, winner: neat.DefaultGenome) -> None:
    """Gerações, a tabela de fases (preset, `--set`, afinação) e o fitness do vencedor no treino."""
    print(f"{state.generation} gerações")
    rows = [("desde a geração", "preset", "--set", "afinação por gradiente")]
    for phase in state.phases:
        settings = phase.settings
        rows.append(
            (
                str(phase.start_generation),
                phase.preset or "sem preset",
                ", ".join(f"{key}={value}" for key, value in settings.overrides) or "-",
                f"{settings.tune_steps} passos, {settings.tune_mode}" if settings.tune_steps > 0 else "-",
            )
        )
    widths = [max(len(row[column]) for row in rows) for column in range(len(rows[0]))]
    for row in rows:
        print("  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip())
    # O neat-python inicia `fitness = None` sem anotação, e o pyright infere o tipo None.
    fitness: float = winner.fitness  # pyright: ignore[reportAssignmentType]
    print(f"vencedor: fitness {fitness:.4f} no treino (MSE {1 / fitness - 1:.4f})")


# ---------------------------------------------------------------------------
# Visualização da topologia da rede
# ---------------------------------------------------------------------------


def draw_network(
    config: neat.Config,
    genome: neat.DefaultGenome,
    input_labels: Sequence[str],
    output_label: str,
    ax: Axes | None = None,
    node_radius: float = 0.035,
) -> Axes:
    """Desenha o genoma como rede: entradas à esquerda, ocultos no meio, saída à direita.

    Cada conexão ativa leva o peso escrito nela (azul positivo, vermelho negativo,
    espessura proporcional ao peso). Entradas que nenhuma conexão ativa usa ficam apagadas.
    `input_labels` dá o rótulo de cada entrada na ordem crescente das chaves (-n, …, -1),
    de cima para baixo no desenho; `output_label` é o que a saída prevê.
    """
    gc = config.genome_config
    input_keys: list[int] = gc.input_keys
    output_keys: list[int] = gc.output_keys
    hidden_keys = sorted(k for k in genome.nodes if k not in input_keys and k not in output_keys)
    n_in = len(input_keys)
    enabled = [cg for cg in genome.connections.values() if cg.enabled]
    used_inputs = {cg.key[0] for cg in enabled}

    def _ys(n: int) -> list[float]:
        return [0.5] if n == 1 else [1 - i / (n - 1) for i in range(n)]

    # A entrada de menor chave fica no topo.
    labels = dict(zip(sorted(input_keys), input_labels, strict=True))
    positions: dict[int, tuple[float, float]] = {}
    for k, y in zip(sorted(input_keys), _ys(n_in)):
        positions[k] = (0.0, y)
    for k, y in zip(output_keys, _ys(len(output_keys))):
        positions[k] = (1.0, y)
    for k, y in zip(hidden_keys, _ys(max(len(hidden_keys), 1))):
        positions[k] = (0.5, y)

    if ax is None:
        _, ax = plt.subplots(figsize=(10, max(5, n_in * 0.6)))

    max_weight = max((abs(cg.weight) for cg in enabled), default=1.0)
    for cg in enabled:
        src, dst = cg.key
        (x0, y0), (x1, y1) = positions[src], positions[dst]
        color = "#2166ac" if cg.weight > 0 else "#d6604d"
        ax.annotate(
            "",
            xy=(x1 - node_radius, y1),
            xytext=(x0 + node_radius, y0),
            arrowprops=dict(
                arrowstyle="-|>", color=color, lw=0.8 + 3 * abs(cg.weight) / max_weight, alpha=0.75
            ),
        )
        tx, ty = x0 + 0.3 * (x1 - x0), y0 + 0.3 * (y1 - y0)
        ax.text(
            tx, ty, f"{cg.weight:+.2f}", fontsize=8, color=color, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=5,
        )

    for key, (x, y) in positions.items():
        if key in input_keys:
            label = labels[key]
            color, alpha = "#aec6e8", 1.0 if key in used_inputs else 0.25
        elif key in output_keys:
            node = genome.nodes[key]
            label = f"saída\n{node.activation}"
            color, alpha = "#b6d7a8", 1.0
        else:
            node = genome.nodes[key]
            label = f"{key}\n{node.activation}\n{node.aggregation}"
            color, alpha = "#ffe599", 1.0
        ax.add_patch(
            mpatches.Circle((x, y), node_radius, fc=color, ec="black", lw=0.8, alpha=alpha, zorder=3)
        )
        ax.text(x, y, label, ha="center", va="center", fontsize=7, alpha=max(alpha, 0.5), zorder=4)

    ax.legend(
        handles=[
            mpatches.Patch(color="#aec6e8", label="entrada"),
            mpatches.Patch(color="#ffe599", label="neurônio oculto"),
            mpatches.Patch(color="#b6d7a8", label=f"saída ({output_label})"),
            mlines.Line2D([], [], color="#2166ac", label="peso positivo"),
            mlines.Line2D([], [], color="#d6604d", label="peso negativo"),
        ],
        loc="lower right",
        fontsize=8,
    )
    ax.set_xlim(-0.12, 1.12)
    ax.set_ylim(-0.08, 1.08)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"Rede vencedora: {len(hidden_keys)} neurônios ocultos, {len(enabled)} conexões ativas")
    return ax


def print_genome(genome: neat.DefaultGenome, config: neat.Config, input_labels: Sequence[str]) -> None:
    """Os genes de nó e de conexão do genoma; as entradas aparecem pelo rótulo (mesma ordem de `draw_network`)."""
    labels = dict(zip(sorted(config.genome_config.input_keys), input_labels, strict=True))
    print("genes de nó (os neurônios além das entradas)")
    for key, node in sorted(genome.nodes.items()):
        print(f"  nó {key:<4} ativação {node.activation:<9} agregação {node.aggregation:<8} bias {node.bias:+.3f}")

    print("\ngenes de conexão (origem → destino: peso)")
    for (src, dst), conn in sorted(genome.connections.items()):
        status = "" if conn.enabled else "   (desligada: o gene existe, mas não conta)"
        print(f"  {labels.get(src, src)!s:>7} → {dst:<4}: {conn.weight:+.3f}{status}")


# ---------------------------------------------------------------------------
# Pesos sobre a janela
# ---------------------------------------------------------------------------


def plot_window_weights(
    weights: dict[str, np.ndarray],
    ax: Axes | None = None,
) -> Axes:
    """Barras com o peso de cada posição da janela, um grupo de barras por preditor."""
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))

    n = len(next(iter(weights.values())))
    width = 0.8 / len(weights)
    positions = np.arange(n)
    for i, (name, w) in enumerate(weights.items()):
        ax.bar(positions + i * width - 0.4 + width / 2, w, width, label=name)

    ax.set_xticks(positions, [f"y[n-{n - 1 - p}]" if p < n - 1 else "y[n]" for p in positions])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Posição na janela (mais antigo → mais recente)")
    ax.set_ylabel("Peso na escala original")
    ax.set_title("Quanto cada valor da janela pesa na previsão")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    return ax
