"""Treino guiado: um passo a passo no terminal que monta as linhas de comando do `train`.

Cada passo é uma função que pergunta, grava a resposta no rascunho e diz se avança ou volta.
O passo a passo só devolve a lista de argumentos (uma por treino); quem roda é o `train`,
então as validações de opções ficam num lugar só.
"""

from __future__ import annotations

import re
import shlex
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel

from function_predictor import RUNS_DIR
from function_predictor.methods import METHODS, method_of
from function_predictor.methods.base import Method
from function_predictor.methods.mlp_method import MLP
from function_predictor.methods.neat_method import NEAT
from function_predictor.methods.pysr_method import PYSR
from function_predictor.mlp_core.state import MlpState
from function_predictor.neat_core.trainer import TrainingState, preset_description, preset_names
from function_predictor.problem import Problem
from function_predictor.problems import PROBLEMS
from function_predictor.problems.fx import FX, function_of
from function_predictor.problems.fx.curve import FUNCTION_NAMES
from function_predictor.prompts import Choice, Prompter, QuestionaryPrompter
from function_predictor.pysr_core.state import DEFAULT_ITERATIONS, PysrState
from function_predictor.run_state import InvalidSettings, load_state_file
from function_predictor.train import run_train

BACK = "__back__"
QUIT = "__quit__"
ALL_FUNCTIONS = "__all__"
NEW_RUN = "__new__"
RUN_NOW = "__run__"

# Nome de treino aceito: vira pasta em runs/ e argumento de `--run`
RUN_NAME = re.compile(r"^[\w.-]+$")

# O que identifica um treino numa linha de comando: o resto são opções e duração
IDENTITY_FLAGS = ("--problem", "--function", "--method", "--run")

ADAM_STEPS = 20


@dataclass
class Target:
    """Um treino do pedido: `state` é o estado salvo quando ele continua, e None quando é novo."""

    function: str | None
    run: str
    state: Any = None
    skipped: str | None = None  # motivo de o treino não entrar na lista (todas as 8)

    @property
    def continues(self) -> bool:
        return self.state is not None


@dataclass
class Draft:
    """O que os passos já decidiram."""

    problem: Problem | None = None
    function: str | None = None  # nome da função, ALL_FUNCTIONS, ou None quando o problema não tem função
    method: Method | None = None
    targets: list[Target] = field(default_factory=list)
    new_args: list[str] = field(default_factory=list)  # opções dos treinos novos
    continue_args: list[str] = field(default_factory=list)  # opções dos treinos que continuam
    duration_args: list[str] = field(default_factory=list)

    @property
    def runnable(self) -> list[Target]:
        return [target for target in self.targets if target.skipped is None]

    def argvs(self) -> list[list[str]]:
        assert self.problem is not None and self.method is not None
        result = []
        for target in self.runnable:
            argv = ["--problem", self.problem.name]
            if target.function is not None:
                argv += ["--function", target.function]
            argv += ["--method", self.method.name, "--run", target.run]
            argv += self.continue_args if target.continues else self.new_args
            result.append(argv + self.duration_args)
        return result


@dataclass(frozen=True)
class Context:
    prompter: Prompter
    console: Console
    runs_dir: Path


@dataclass(frozen=True)
class Step:
    title: str
    run: Callable[[Context, Draft], bool]  # True avança, False volta
    applies: Callable[[Draft], bool] = lambda draft: True


def labelled(name: str, summary: str) -> str:
    return f"{name:<12}{summary}"


def select(ctx: Context, question: str, choices: Sequence[Choice], *, back: bool = True, default: str | None = None) -> str:
    """Pergunta com "Voltar" (quando `back`) e "Sair" ao fim; "Sair" levanta KeyboardInterrupt, como o Ctrl+C."""
    options = [*choices, *([Choice("Voltar", BACK)] if back else []), Choice("Sair", QUIT)]
    answer = ctx.prompter.select(question, options, default=default)
    if answer == QUIT:
        raise KeyboardInterrupt
    return answer


def ask_number(ctx: Context, question: str, *, integer: bool) -> str:
    """Pergunta um número positivo até vir um válido; devolve o texto no formato do argumento."""
    while True:
        text = ctx.prompter.text(question).strip().replace(",", ".")
        try:
            value = int(text) if integer else float(text)
        except ValueError:
            value = 0
        if value > 0:
            return str(value) if integer else f"{value:g}"
        ctx.console.print("[red]Digite um número maior que zero.[/]")


# ── Estados salvos ──────────────────────────────────────────────────────────


def progress_of(state: Any) -> str:
    """Até onde o treino chegou, na unidade do método."""
    if isinstance(state, TrainingState):
        return f"geração {state.generation}"
    if isinstance(state, MlpState):
        return f"rodada {state.round}, época {state.epoch}"
    if isinstance(state, PysrState):
        return f"iteração {state.iterations}"
    return "?"


def load_target_state(path: Path) -> Any | None:
    """O estado salvo em `path`, ou None quando ele não carrega ou não é de nenhum método."""
    try:
        state = load_state_file(path)
        method_of(state)
    except Exception:  # noqa: BLE001 - qualquer falha de leitura só tira o treino da lista
        return None
    return state


def function_in(state: Any) -> str | None:
    try:
        return function_of(state.problem_options)
    except InvalidSettings:
        return None


def list_runs(problem: Problem, method: Method, function: str | None, runs_dir: Path) -> list[Target]:
    """Os treinos de `runs/<pasta do problema>/` que o método gravou; no fx, só os da função."""
    found = []
    for path in sorted((runs_dir / problem.folder).glob("*/state.pkl")):
        state = load_target_state(path)
        if state is None or method_of(state) is not method:
            continue
        if function is not None and function_in(state) != function:
            continue
        found.append(Target(function, path.parent.name, state))
    return found


def unique_run(problem: Problem, runs_dir: Path, base: str) -> str:
    name, number = base, 1
    while (runs_dir / problem.folder / name / "state.pkl").exists():
        number += 1
        name = f"{base}_{number}"
    return name


def all_targets(problem: Problem, method: Method, runs_dir: Path) -> list[Target]:
    """Um treino `<função>_<método>` por função: continua o que existe e cria o que falta."""
    targets = []
    for function in FUNCTION_NAMES:
        run = f"{function}_{method.name}"
        path = runs_dir / problem.folder / run / "state.pkl"
        if not path.exists():
            targets.append(Target(function, run))
            continue
        state = load_target_state(path)
        if state is None:
            targets.append(Target(function, run, skipped="o estado não carrega"))
        elif method_of(state) is not method:
            targets.append(Target(function, run, skipped=f"o estado é do método {method_of(state).name}"))
        elif function_in(state) != function:
            targets.append(Target(function, run, skipped=f"o estado é da função {function_in(state)}"))
        else:
            targets.append(Target(function, run, state))
    return targets


# ── Passos ──────────────────────────────────────────────────────────────────


def step_problem(ctx: Context, draft: Draft) -> bool:
    choices = [Choice(labelled(name, problem.summary), name) for name, problem in PROBLEMS.items()]
    answer = select(ctx, "Qual problema?", choices, back=False, default=draft.problem.name if draft.problem else None)
    draft.problem = PROBLEMS[answer]
    if draft.problem is not FX:
        draft.function = None
    return True


def step_function(ctx: Context, draft: Draft) -> bool:
    choices = [Choice(name, name) for name in FUNCTION_NAMES]
    choices.append(Choice(f"Todas as {len(FUNCTION_NAMES)}, uma depois da outra", ALL_FUNCTIONS))
    answer = select(ctx, "Qual função?", choices, default=draft.function)
    if answer == BACK:
        return False
    draft.function = answer
    return True


def step_method(ctx: Context, draft: Draft) -> bool:
    assert draft.problem is not None
    choices = [Choice(labelled(name, method.summary), name) for name, method in METHODS.items()]
    answer = select(ctx, "Qual método?", choices, default=draft.method.name if draft.method else None)
    if answer == BACK:
        return False
    draft.method = METHODS[answer]
    if draft.function == ALL_FUNCTIONS:
        draft.targets = all_targets(draft.problem, draft.method, ctx.runs_dir)
    return True


def step_run(ctx: Context, draft: Draft) -> bool:
    assert draft.problem is not None and draft.method is not None
    existing = list_runs(draft.problem, draft.method, draft.function, ctx.runs_dir)
    choices = [Choice("Treino novo", NEW_RUN)]
    choices += [Choice(f"Continuar '{target.run}'  ({progress_of(target.state)})", target.run) for target in existing]
    answer = select(ctx, "Treino novo ou continuar um que existe?", choices)
    if answer == BACK:
        return False
    if answer != NEW_RUN:
        draft.targets = [target for target in existing if target.run == answer]
        return True

    base = f"{draft.function}_{draft.method.name}" if draft.function else draft.method.name
    suggested = unique_run(draft.problem, ctx.runs_dir, base)
    while True:
        name = ctx.prompter.text("Nome do treino", default=suggested).strip()
        if not RUN_NAME.match(name):
            ctx.console.print("[red]Use letras, números, '_', '-' ou '.', sem espaços.[/]")
        elif (ctx.runs_dir / draft.problem.folder / name / "state.pkl").exists():
            ctx.console.print(f"[red]Já existe um treino chamado '{escape(name)}'; escolha outro nome.[/]")
        else:
            break
    draft.targets = [Target(draft.function, name)]
    return True


def neat_options(ctx: Context, draft: Draft) -> bool:
    continuing = [target for target in draft.runnable if target.continues]
    fresh = [target for target in draft.runnable if not target.continues]
    open_phase = False
    if continuing:
        for target in continuing:
            phase = target.state.phases[-1]
            tuning = f"afinação com Adam, {phase.settings.tune_steps} passos" if phase.settings.tune_steps else "sem afinação"
            ctx.console.print(f"  {escape(target.run)}: fase atual desde a geração {phase.start_generation}, preset {phase.preset or 'nenhum'}, {tuning}")
        answer = select(
            ctx,
            "O que fazer com a fase dos treinos que continuam?",
            [Choice("Continuar a fase atual", "keep"), Choice("Abrir uma fase nova", "open")],
        )
        if answer == BACK:
            return False
        open_phase = answer == "open"

    args: list[str] = []
    if fresh or open_phase:
        none = Choice("nenhum  só o config/neat.cfg", "")
        presets = [Choice(labelled(name, preset_description(name)), name) for name in preset_names()]
        preset = select(ctx, "Qual preset?", [none, *presets])
        if preset == BACK:
            return False
        if preset:
            args += ["--preset", preset]
        tune = select(
            ctx,
            "Afinar os pesos com Adam?",
            [Choice("Não, NEAT puro", "0"), Choice(f"Sim, {ADAM_STEPS} passos por genoma", str(ADAM_STEPS)), Choice("Outro número de passos", "other")],
        )
        if tune == BACK:
            return False
        if tune == "other":
            tune = ask_number(ctx, "Quantos passos de Adam?", integer=True)
        if tune != "0":
            args += ["--tune-steps", tune]
    draft.new_args = args
    draft.continue_args = [*args, "--new-phase"] if open_phase else []
    return True


def mlp_options(ctx: Context, draft: Draft) -> bool:
    answer = select(
        ctx,
        "Podar a rede?",
        [Choice("Sim, treina e depois poda por magnitude", "--prune"), Choice("Não, só a rede cheia", "--no-prune")],
    )
    if answer == BACK:
        return False
    draft.new_args, draft.continue_args = [answer], []
    return True


def pysr_options(ctx: Context, draft: Draft) -> bool:
    answer = select(
        ctx,
        "Usar todos os núcleos (modo paralelo)?",
        [
            Choice("Não, um núcleo e determinístico: a mesma semente dá a mesma fórmula", "--no-parallel"),
            Choice("Sim, mais rápido e sem reprodutibilidade", "--parallel"),
        ],
    )
    if answer == BACK:
        return False
    draft.new_args, draft.continue_args = [answer], []
    return True


# Opções que pedem pergunta: o NEAT sempre (ao continuar escolhe-se a fase); MLP e PySR só em treino novo,
# porque num treino que continua elas ficam travadas no que foi gravado.
OPTION_SCREENS: dict[Method, Callable[[Context, Draft], bool]] = {NEAT: neat_options, MLP: mlp_options, PYSR: pysr_options}


def options_apply(draft: Draft) -> bool:
    return draft.method is NEAT or any(not target.continues for target in draft.runnable)


def step_options(ctx: Context, draft: Draft) -> bool:
    assert draft.method is not None
    draft.new_args, draft.continue_args = [], []
    return OPTION_SCREENS[draft.method](ctx, draft)


@dataclass(frozen=True)
class Duration:
    flag: str | None  # opção do método que conta passos (gerações, iterações); None quando não há
    unit: str
    open_label: str  # a opção que não pede número
    endless: bool  # se a opção sem número roda até o Ctrl+C


DURATIONS: dict[Method, Duration] = {
    NEAT: Duration("--generations", "gerações", "Até o Ctrl+C (ou o fitness_threshold do cfg)", endless=True),
    MLP: Duration(None, "", "Até terminar", endless=False),
    PYSR: Duration("--iterations", "iterações", f"O padrão ({DEFAULT_ITERATIONS} iterações)", endless=False),
}


def step_duration(ctx: Context, draft: Draft) -> bool:
    assert draft.method is not None
    spec = DURATIONS[draft.method]
    in_sequence = draft.function == ALL_FUNCTIONS
    choices = []
    if spec.flag:
        choices.append(Choice(f"Um número de {spec.unit}", "steps"))
    choices.append(Choice("Um número de minutos de relógio (soma com o tempo já gasto)", "minutes"))
    # Cada função da sequência termina sozinha: sem parada própria, a primeira nunca daria a vez à seguinte.
    if not (in_sequence and spec.endless):
        choices.append(Choice(spec.open_label, "open"))
    each = " em cada função" if in_sequence else ""
    answer = select(ctx, f"Por quanto tempo{each}?", choices)
    if answer == BACK:
        return False
    if answer == "steps":
        assert spec.flag is not None
        draft.duration_args = [spec.flag, ask_number(ctx, f"Quantas {spec.unit}{each}?", integer=True)]
    elif answer == "minutes":
        draft.duration_args = ["--minutes", ask_number(ctx, f"Quantos minutos{each}?", integer=False)]
    else:
        draft.duration_args = []
    return True


def command_line(argv: Sequence[str]) -> str:
    return shlex.join(["uv", "run", "train", *argv])


def summary_lines(draft: Draft) -> list[str]:
    assert draft.problem is not None and draft.method is not None
    lines = [f"Problema {draft.problem.name}, método {draft.method.name}"]
    for target in draft.targets:
        if target.skipped:
            status = f"pulado: {target.skipped}"
        elif target.continues:
            status = f"continua da {progress_of(target.state)}"
        else:
            status = "novo"
        lines.append(f"  {target.run}: {status}")
    lines.append("")
    lines += [command_line(argv) for argv in draft.argvs()] or ["Nenhum treino a rodar."]
    return lines


def step_summary(ctx: Context, draft: Draft) -> bool:
    ctx.console.print(Panel(escape("\n".join(summary_lines(draft))), title="Resumo", title_align="left"))
    choices = [Choice("Sim, rodar", RUN_NOW)] if draft.runnable else []
    answer = select(ctx, "Rodar?", choices)
    return answer == RUN_NOW


STEPS = [
    Step("Problema", step_problem),
    Step("Função", step_function, lambda draft: draft.problem is FX),
    Step("Método", step_method),
    Step("Treino novo ou continuar", step_run, lambda draft: draft.function != ALL_FUNCTIONS),
    Step("Opções do método", step_options, options_apply),
    Step("Duração", step_duration),
    Step("Resumo", step_summary),
]


def guided_argvs(prompter: Prompter, console: Console, runs_dir: Path = RUNS_DIR) -> list[list[str]]:
    """Percorre os passos e devolve a lista de argumentos, uma por treino; vazia quando a pessoa sai."""
    ctx, draft = Context(prompter, console, runs_dir), Draft()
    index, direction = 0, 1
    try:
        while index < len(STEPS):
            step = STEPS[index]
            if step.applies(draft):
                console.print(f"\n[bold cyan]── {step.title} ──[/]")
                direction = 1 if step.run(ctx, draft) else -1
            index += direction
    except KeyboardInterrupt:
        console.print("\nSaiu sem rodar nada.")
        return []
    return draft.argvs()


# ── Execução e próximos passos ──────────────────────────────────────────────


def flag_value(argv: Sequence[str], flag: str) -> str | None:
    return next((value for name, value in zip(argv, argv[1:]) if name == flag), None)


def resume_command(argv: Sequence[str]) -> str:
    """O comando que continua o treino de `argv`: só o que o identifica, sem duração nem opções de fase."""
    words: list[str] = []
    for name, value in zip(argv, argv[1:]):
        if name in IDENTITY_FLAGS:
            words += [name, value]
    return command_line(words)


def print_next_steps(console: Console, started: Sequence[list[str]], pending: Sequence[list[str]]) -> None:
    """Notebook que abre os treinos que rodaram (`started`) e o comando que continua; `pending` são os que não terminaram."""
    steps: list[tuple[str, str]] = []
    resume = [("Retomar de onde parou" if len(pending) > 1 else "Continuar o treino", resume_command(argv)) for argv in pending]
    if started:
        problem = PROBLEMS[flag_value(started[0], "--problem") or ""]
        method = flag_value(started[0], "--method") or ""
        single = len(started) == 1
        run_hint = flag_value(started[0], "--run") if single else f"<função>_{method}"
        steps.append((f'Ver o treino no notebook (na célula Setup, troque RUN = "{run_hint}")', f"uv run jupyter notebook notebooks/{problem.folder}.ipynb"))
        if not pending:
            resume = [("Continuar o treino", resume_command(started[0]))] if single else [
                ("Continuar um treino", f"uv run train --problem {problem.name} --function <função> --method {method} --run {run_hint}")
            ]
    steps += resume

    console.print()
    console.print("[bold]Próximos passos[/]")
    for number, (action, command) in enumerate(steps, 1):
        console.print(f"  {number}. {escape(action)}  [dim]{escape(command)}[/]")


def execute(argvs: Sequence[list[str]], console: Console, run: Callable[[list[str]], bool] = run_train) -> None:
    """Roda os treinos um depois do outro. O Ctrl+C ou um erro para a sequência; os que não rodaram ficam em "Próximos passos"."""
    started = list(argvs)
    pending: list[list[str]] = []
    for index, argv in enumerate(argvs):
        name = flag_value(argv, "--run") or ""
        if len(argvs) > 1:
            console.print(f"\n[bold cyan]── {index + 1}/{len(argvs)}: {escape(name)} ──[/]")
        try:
            interrupted = run(argv)
        except SystemExit as stop:
            # O argparse já escreveu o erro; a sequência não segue com um treino mal pedido.
            if stop.code in (0, None):
                continue
            console.print(f"\n[red]O treino '{escape(name)}' parou com erro (código {stop.code}); os seguintes não rodaram.[/]")
            started, pending = list(argvs[:index]), list(argvs[index:])
            break
        if interrupted:
            started, pending = list(argvs[: index + 1]), list(argvs[index:])
            break
    print_next_steps(console, started, pending)


def guided_training(prompter: Prompter | None = None, console: Console | None = None) -> None:
    """O passo a passo inteiro: pergunta, roda os treinos e mostra os próximos passos."""
    console = console or Console(highlight=False, emoji=False)
    argvs = guided_argvs(prompter or QuestionaryPrompter(), console)
    if argvs:
        execute(argvs, console)
