"""Junta os resultados de benchmarks/results/ numa tabela em markdown.

    uv run python benchmarks/summarize.py
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def engine_label(result: dict) -> str:
    if result["engine"] == "tensorneat":
        return f"TensorNEAT (teto {result['max_nodes']} nós, {result['max_species']} espécies)"
    return "neat-python"


def main() -> None:
    runs: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for path in sorted(RESULTS_DIR.glob("*.json")):
        result = json.loads(path.read_text())
        # A tabela compara motores do NEAT; a régua de rede densa tem relatório próprio
        if result["engine"] == "dense-prune":
            continue
        runs[(engine_label(result), result["pop"])].append(result)

    print(
        "| Motor | População | Segundos por geração (mediana) | Compilação inicial | "
        "MSE de teste do melhor | Espécies no fim | Tamanho do melhor (nós ocultos+saída / conexões) |"
    )
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for (label, pop), results in sorted(runs.items(), key=lambda item: (item[0][1], item[0][0])):
        results.sort(key=lambda r: r["seed"])
        medians = " · ".join(f"{np.median(r['seconds_per_generation']):.3f}" for r in results)
        compile_s = " · ".join(f"{r['compile_seconds']:.1f} s" for r in results if "compile_seconds" in r) or "—"
        mse = " · ".join(f"{r['best_test_mse']:.4f}" for r in results)
        species = " · ".join(str(r["species_per_generation"][-1]) for r in results)
        size = " · ".join(f"{r['best_nodes']}/{r['best_enabled_conns']}" for r in results)
        pop_text = f"{pop:,}".replace(",", ".")
        print(f"| {label} | {pop_text} | {medians} | {compile_s} | {mse} | {species} | {size} |")

    largest = [
        (r["pop"], r["seed"], r["largest_final_nodes"], r["largest_final_conns"])
        for results in runs.values()
        for r in results
        if "largest_final_nodes" in r
    ]
    if largest:
        print("\nMaior rede da população final do neat-python (nós ocultos+saída / conexões):")
        for pop, seed, nodes, conns in sorted(largest):
            print(f"- população {pop}, semente {seed}: {nodes}/{conns}")


if __name__ == "__main__":
    main()
