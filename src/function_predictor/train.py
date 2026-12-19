"""Comando `train`: treina qualquer problema com qualquer método, salvando o estado a cada passo.

    uv run train                                                          # sozinho, num terminal: abre o passo a passo guiado
    uv run train --problem next-value --method neat --run main
    uv run train --problem next-value --method neat --generations 100   # mais 100 gerações e para
    uv run train --problem next-value --method neat --tune-steps 20     # afina os pesos com 20 passos de Adam
    uv run train --problem next-value --method neat --preset explore    # config/presets/explore.cfg por cima do cfg base
    uv run train --problem next-value --method neat --preset refine --tune-steps 20 --new-phase   # fase nova a partir da geração atual
    uv run train --problem next-value --method neat --seed 1 --minutes 30
    uv run train --problem next-value --method mlp --run rede_podada
    uv run train --problem next-value --method mlp --hidden 30,30 --no-prune
    uv run train --problem fx --function sine --method neat --run seno_neat

Um treino que já tem estado salvo continua de onde parou, com as opções com que
foi gravado; continuar com opções diferentes, ou com outro método, para com erro.
No NEAT, --new-phase troca as opções a partir da geração atual: o treino guarda uma
fase para cada trecho (preset, --set, --tune-steps, --tune-mode).

Sem nenhum argumento, num terminal, abre o passo a passo guiado (interactive.py), que monta
as linhas de comando acima e as roda uma depois da outra. Com qualquer argumento, ou fora
de um terminal, vale a linha de comando.
"""

from __future__ import annotations

import argparse
import sys

from function_predictor.methods import METHODS, method_of
from function_predictor.problems import PROBLEMS
from function_predictor.run_state import InvalidSettings, load_state_file, run_state_path

DEFAULT_RUN = "main"


def option_flag(dest: str) -> str:
    return "--" + dest.replace("_", "-")


def run_train(argv: list[str]) -> bool:
    """Treina o que `argv` pede, como a linha de comando. Devolve True quando o Ctrl+C interrompeu o treino."""
    parser = argparse.ArgumentParser(
        prog="train",
        description="Treina um problema com um método, salvando o estado para pausar e continuar.",
    )
    parser.add_argument("--problem", required=True, choices=PROBLEMS, help="o problema a treinar")
    parser.add_argument("--method", required=True, choices=METHODS, help="o método de treino")
    parser.add_argument("--run", default=DEFAULT_RUN, help="nome do treino (pasta em runs/<problema>/)")
    parser.add_argument(
        "--seed", type=int, help="semente do treino (padrão: a do método; num treino salvo, a gravada)"
    )
    parser.add_argument(
        "--minutes",
        type=float,
        help="para depois de M minutos de relógio, somando as sessões do mesmo treino (padrão: não para)",
    )
    for problem in PROBLEMS.values():
        problem.add_arguments(parser)
    for method in METHODS.values():
        method.add_arguments(parser)
    args = parser.parse_args(argv)

    problem = PROBLEMS[args.problem]
    method = METHODS[args.method]

    # Cada opção vale só para o problema ou o método dono dela.
    for kind, chosen, group in (("problema", problem, PROBLEMS), ("método", method, METHODS)):
        for other_name, other in group.items():
            if other is chosen:
                continue
            for dest in other.option_names:
                if getattr(args, dest) is not None:
                    parser.error(
                        f"{option_flag(dest)} é uma opção do {kind} '{other_name}'; "
                        f"este treino usa o {kind} '{chosen.name}'."
                    )

    state_path = run_state_path(problem, args.run)
    if state_path.exists():
        recorded = method_of(load_state_file(state_path))
        if recorded is not method:
            parser.error(
                f"o treino '{args.run}' foi gravado com o método '{recorded.name}'; "
                f"--method {method.name} não continua ele."
            )

    try:
        return method.train(
            problem,
            problem.read_options(args),
            args.run,
            state_path,
            args.seed,
            args.minutes,
            args,
        )
    except InvalidSettings as error:
        parser.exit(2, f"{parser.prog}: erro: {error}\n")


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    # Sem argumentos e com terminal de verdade, o passo a passo monta os argumentos; nos demais casos vale a linha de comando.
    if not argv and sys.stdin.isatty() and sys.stdout.isatty():
        from function_predictor.interactive import guided_training

        guided_training()
        return
    run_train(argv)


if __name__ == "__main__":
    main()
