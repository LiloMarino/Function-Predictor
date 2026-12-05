"""Visualizações para análise de treino e resultado do NEAT."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator
import neat

from function_predictor.datasets import SequenceSample
from function_predictor.neat_core.evaluator import (
    WindowPredictor,
    WindowSet,
    network_predictor,
    one_step_errors,
    predict_sequence,
    predictor_mse,
)


# ---------------------------------------------------------------------------
# Gráficos de treino
# ---------------------------------------------------------------------------


def plot_mse_history(
    stats: neat.StatisticsReporter,
    config: neat.Config,
    window_sets: dict[str, WindowSet],
    baseline_mse: dict[str, float],
    ax: Axes | None = None,
    max_points: int = 200,
    scored_genome: Callable[[neat.DefaultGenome], neat.DefaultGenome] = lambda genome: genome,
) -> Axes:
    """MSE do melhor genoma de cada geração em cada conjunto, com as linhas de base como réguas.

    Eixo em escala log: cada marca é 10× menor que a anterior. Com muitas
    gerações, avalia só `max_points` delas, espaçadas por igual. `scored_genome`
    dá a rede que recebeu o fitness a partir do genoma salvo.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))

    genomes = stats.most_fit_genomes
    gens = np.unique(np.linspace(0, len(genomes) - 1, min(max_points, len(genomes))).astype(int))
    nets = [neat.nn.FeedForwardNetwork.create(scored_genome(genomes[g]), config) for g in gens]
    for name, window_set in window_sets.items():
        mse = [predictor_mse(network_predictor(net), window_set) for net in nets]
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
    return ax


def plot_species(
    stats: neat.StatisticsReporter,
    ax: Axes | None = None,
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
    return ax


def plot_complexity(
    stats: neat.StatisticsReporter,
    ax: Axes | None = None,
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
    return ax


# ---------------------------------------------------------------------------
# Visualização da topologia da rede
# ---------------------------------------------------------------------------


def draw_network(
    config: neat.Config,
    genome: neat.DefaultGenome,
    ax: Axes | None = None,
    node_radius: float = 0.035,
) -> Axes:
    """Desenha o genoma como rede: entradas à esquerda, ocultos no meio, saída à direita.

    Cada conexão ativa leva o peso escrito nela (azul positivo, vermelho negativo,
    espessura proporcional ao peso). Entradas que nenhuma conexão ativa usa ficam apagadas.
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

    # A entrada -1 é o valor mais antigo da janela e a -n_in o mais recente,
    # que fica no topo, mais perto do valor previsto.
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
            offset = n_in + key
            label = "y[n]" if offset == 0 else f"y[n-{offset}]"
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
            mpatches.Patch(color="#aec6e8", label="entrada (valor da janela)"),
            mpatches.Patch(color="#ffe599", label="neurônio oculto"),
            mpatches.Patch(color="#b6d7a8", label="saída (previsão de y[n+1])"),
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


# ---------------------------------------------------------------------------
# Pesos, previsão e extrapolação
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


def plot_one_step_errors(
    predictors: dict[str, WindowPredictor],
    sequence: SequenceSample,
    window_size: int,
    ax: Axes | None = None,
) -> Axes:
    """Erro de cada previsão um passo à frente ao longo da sequência, em desvios da janela."""
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 4))

    steps = range(window_size, len(sequence.y_values))
    for name, predict in predictors.items():
        # O piso evita log(0) quando a previsão é exata.
        errors = np.maximum(one_step_errors(predict, sequence.y_values, window_size), 1e-12)
        ax.plot(steps, errors, linewidth=1.5, label=name)

    ax.set_yscale("log")
    ax.set_xlabel("Passo previsto")
    ax.set_ylabel("Erro (desvios da janela)")
    ax.set_title(sequence.function_name)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, which="both")
    return ax


def plot_extrapolation(
    predictors: dict[str, WindowPredictor],
    sequence: SequenceSample,
    n_known: int,
    window_size: int,
    ax: Axes | None = None,
) -> Axes:
    """Cada preditor continua a sequência sozinho a partir dos `n_known` primeiros valores.

    A parte da sequência depois de `n_known` é a continuação real, para comparar.
    O eixo vertical acompanha a sequência real: um preditor que explode sai do quadro.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 4))

    y = sequence.y_values
    known, future = y[:n_known], y[n_known:]
    future_steps = range(n_known, len(y))

    ax.plot(range(n_known), known, "k-", linewidth=1.5, label="conhecido")
    ax.plot(future_steps, future, "k:", linewidth=1.5, label="continuação real")
    for name, predict in predictors.items():
        extra = predict_sequence(predict, known, window_size, n_steps=len(future))
        ax.plot(future_steps, extra, "--", marker="o", markersize=3, linewidth=1.2, label=name)

    span = float(y.max() - y.min()) or 1.0
    ax.set_ylim(y.min() - 0.3 * span, y.max() + 0.3 * span)
    ax.axvline(x=n_known - 0.5, color="gray", linestyle=":", alpha=0.7)
    ax.set_xlabel("Passo")
    ax.set_ylabel("Valor")
    ax.set_title(sequence.function_name)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    return ax
