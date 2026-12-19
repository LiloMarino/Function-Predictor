"""O passo a passo do `train` monta a lista certa de argumentos; nenhum teste treina."""

from __future__ import annotations

import io
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rich.console import Console

from function_predictor.interactive import ALL_FUNCTIONS, BACK, NEW_RUN, QUIT, RUN_NOW, execute, guided_argvs
from function_predictor.mlp_core.state import MlpSettings, MlpState
from function_predictor.neat_core.trainer import TrainingPhase, TrainingSettings, TrainingState
from function_predictor.problems.fx.curve import FUNCTION_NAMES
from function_predictor.prompts import Choice
from function_predictor.pysr_core.state import PysrState
from function_predictor.run_state import save_state_file

ACCEPT_DEFAULT = object()


class FakePrompter:
    """Responde com um roteiro: cada pergunta consome a próxima resposta, e o roteiro tem de acabar junto com o passo a passo."""

    def __init__(self, *script: Any) -> None:
        self.script = list(script)
        self.asked: list[tuple[str, list[str]]] = []  # a pergunta e os `value` oferecidos

    def select(self, question: str, choices: Sequence[Choice], *, default: str | None = None) -> str:
        values = [choice.value for choice in choices]
        self.asked.append((question, values))
        answer = self._next()
        assert answer in values, f"{answer!r} não está entre as opções de '{question}': {values}"
        return answer

    def text(self, question: str, *, default: str = "") -> str:
        self.asked.append((question, []))
        answer = self._next()
        return default if answer is ACCEPT_DEFAULT else answer

    def _next(self) -> Any:
        answer = self.script.pop(0)
        if answer is KeyboardInterrupt:
            raise KeyboardInterrupt
        return answer


def console() -> Console:
    return Console(file=io.StringIO(), width=300, highlight=False, emoji=False)


def wizard(runs_dir: Path, *script: Any) -> list[list[str]]:
    prompter = FakePrompter(*script)
    argvs = guided_argvs(prompter, console(), runs_dir)
    assert not prompter.script, f"sobrou do roteiro: {prompter.script}"
    return argvs


def save_run(runs_dir: Path, folder: str, run: str, state: Any) -> None:
    save_state_file(state, runs_dir / folder / run / "state.pkl")


def neat_state(generation: int, phases: list[TrainingPhase] | None = None, options: tuple[tuple[str, str], ...] = ()) -> TrainingState:
    state = TrainingState(
        config=None,  # pyright: ignore[reportArgumentType]
        population={},
        species_set=None,  # pyright: ignore[reportArgumentType]
        generation=generation,
        innovation_tracker=None,
        random_state=None,
        stats=None,  # pyright: ignore[reportArgumentType]
        best_genome=None,
        problem_options=options,
    )
    if phases:
        state.phases = phases
    return state


def mlp_state(round: int, epoch: int, options: tuple[tuple[str, str], ...] = ()) -> MlpState:
    return MlpState(
        num_inputs=1,
        settings=MlpSettings(),
        round=round,
        epoch=epoch,
        net={},
        optimizer={},
        masks=[],
        best_validation_mse=0.0,
        best_net={},
        stalled=0,
        generator_state=None,  # pyright: ignore[reportArgumentType]
        full_net=None,
        pruned_net=None,
        pruned_round=0,
        curve=[],
        finished=False,
        problem_options=options,
    )


def pysr_state(iterations: int, options: tuple[tuple[str, str], ...] = ()) -> PysrState:
    return PysrState(num_inputs=1, settings=None, iterations=iterations, regressor=None, problem_options=options)  # pyright: ignore[reportArgumentType]


def test_next_value_neat_new_with_preset_and_generations(tmp_path: Path) -> None:
    argvs = wizard(
        tmp_path,
        "next-value", "neat",
        NEW_RUN, ACCEPT_DEFAULT,
        "refine", "20",
        "steps", "100",
        RUN_NOW,
    )  # fmt: skip
    assert argvs == [
        ["--problem", "next-value", "--method", "neat", "--run", "neat", "--preset", "refine", "--tune-steps", "20", "--generations", "100"]
    ]


def test_new_run_name_gets_a_suffix_when_it_exists(tmp_path: Path) -> None:
    save_run(tmp_path, "next_value", "neat", neat_state(5))
    save_run(tmp_path, "next_value", "neat_2", neat_state(5))
    argvs = wizard(tmp_path, "next-value", "neat", NEW_RUN, ACCEPT_DEFAULT, "", "0", "open", RUN_NOW)
    assert argvs[0][argvs[0].index("--run") + 1] == "neat_3"


def test_next_value_neat_continuing_the_current_phase(tmp_path: Path) -> None:
    phase = TrainingPhase(start_generation=0, preset="refine", settings=TrainingSettings(tune_steps=20))
    save_run(tmp_path, "next_value", "main", neat_state(42, [phase]))
    argvs = wizard(tmp_path, "next-value", "neat", "main", "keep", "minutes", "30", RUN_NOW)
    assert argvs == [["--problem", "next-value", "--method", "neat", "--run", "main", "--minutes", "30"]]


def test_neat_continuing_with_a_new_phase(tmp_path: Path) -> None:
    save_run(tmp_path, "next_value", "main", neat_state(42))
    argvs = wizard(tmp_path, "next-value", "neat", "main", "open", "explore", "0", "open", RUN_NOW)
    assert argvs == [["--problem", "next-value", "--method", "neat", "--run", "main", "--preset", "explore", "--new-phase"]]


def test_runs_of_another_method_or_function_are_not_offered(tmp_path: Path) -> None:
    save_run(tmp_path, "fx", "sine_neat", neat_state(3, options=(("function", "sine"),)))
    save_run(tmp_path, "fx", "cubic_neat", neat_state(3, options=(("function", "cubic"),)))
    save_run(tmp_path, "fx", "sine_mlp", mlp_state(0, 1, options=(("function", "sine"),)))
    (tmp_path / "fx" / "broken").mkdir()
    (tmp_path / "fx" / "broken" / "state.pkl").write_bytes(b"not a pickle")
    prompter = FakePrompter("fx", "sine", "neat", QUIT)
    assert guided_argvs(prompter, console(), tmp_path) == []
    offered = prompter.asked[-1][1]
    assert offered == [NEW_RUN, "sine_neat", BACK, QUIT]


def test_fx_one_function_mlp_without_pruning(tmp_path: Path) -> None:
    argvs = wizard(tmp_path, "fx", "cubic", "mlp", NEW_RUN, ACCEPT_DEFAULT, "--no-prune", "open", RUN_NOW)
    assert argvs == [["--problem", "fx", "--function", "cubic", "--method", "mlp", "--run", "cubic_mlp", "--no-prune"]]


def test_fx_all_functions_pysr_with_iterations(tmp_path: Path) -> None:
    argvs = wizard(tmp_path, "fx", ALL_FUNCTIONS, "pysr", "--no-parallel", "steps", "40", RUN_NOW)
    assert [argv[argv.index("--run") + 1] for argv in argvs] == [f"{name}_pysr" for name in FUNCTION_NAMES]
    assert len(argvs) == 8
    assert argvs[0] == ["--problem", "fx", "--function", "linear", "--method", "pysr", "--run", "linear_pysr", "--no-parallel", "--iterations", "40"]


def test_fx_all_functions_continue_existing_and_skip_other_methods(tmp_path: Path) -> None:
    save_run(tmp_path, "fx", "sine_pysr", pysr_state(30, options=(("function", "sine"),)))
    save_run(tmp_path, "fx", "linear_pysr", mlp_state(0, 1, options=(("function", "linear"),)))
    argvs = wizard(tmp_path, "fx", ALL_FUNCTIONS, "pysr", "--parallel", "open", RUN_NOW)
    by_run = {argv[argv.index("--run") + 1]: argv for argv in argvs}
    assert "linear_pysr" not in by_run
    assert len(by_run) == 7
    # O que continua não leva opção do método: elas ficam travadas no que o treino gravou.
    assert "--parallel" not in by_run["sine_pysr"]
    assert "--parallel" in by_run["cubic_pysr"]


def test_endless_duration_is_not_offered_for_all_functions(tmp_path: Path) -> None:
    prompter = FakePrompter("fx", ALL_FUNCTIONS, "neat", "", "0", "minutes", "5", RUN_NOW)
    argvs = guided_argvs(prompter, console(), tmp_path)
    duration = next(values for question, values in prompter.asked if question.startswith("Por quanto tempo"))
    assert "open" not in duration
    assert all(argv[-2:] == ["--minutes", "5"] for argv in argvs)


def test_back_returns_to_the_previous_step(tmp_path: Path) -> None:
    prompter = FakePrompter("next-value", "neat", BACK, "mlp", NEW_RUN, ACCEPT_DEFAULT, "--prune", "open", RUN_NOW)
    argvs = guided_argvs(prompter, console(), tmp_path)
    assert argvs == [["--problem", "next-value", "--method", "mlp", "--run", "mlp", "--prune"]]
    assert [question for question, _ in prompter.asked].count("Qual método?") == 2


def test_back_from_the_summary_reopens_the_duration(tmp_path: Path) -> None:
    prompter = FakePrompter("next-value", "mlp", NEW_RUN, ACCEPT_DEFAULT, "--prune", "open", BACK, "minutes", "10", RUN_NOW)
    argvs = guided_argvs(prompter, console(), tmp_path)
    assert argvs[0][-2:] == ["--minutes", "10"]


def test_ctrl_c_in_a_prompt_leaves_without_argv(tmp_path: Path) -> None:
    assert wizard(tmp_path, "next-value", KeyboardInterrupt) == []


def test_quit_choice_leaves_without_argv(tmp_path: Path) -> None:
    assert wizard(tmp_path, "next-value", "neat", QUIT) == []


def test_sequence_stops_at_ctrl_c_and_lists_the_rest_to_resume() -> None:
    argvs = [["--problem", "fx", "--function", name, "--method", "neat", "--run", f"{name}_neat", "--generations", "1"] for name in ("linear", "cubic", "sine")]
    ran: list[str] = []

    def run(argv: list[str]) -> bool:
        ran.append(argv[argv.index("--run") + 1])
        return len(ran) == 2  # o segundo treino leva o Ctrl+C

    output = console()
    execute(argvs, output, run)
    assert ran == ["linear_neat", "cubic_neat"]
    text = output.file.getvalue()  # pyright: ignore[reportAttributeAccessIssue]
    assert "Próximos passos" in text
    assert "uv run train --problem fx --function cubic --method neat --run cubic_neat" in text
    assert "--function sine" in text
    assert "--function linear" not in text


def test_sequence_stops_at_an_error() -> None:
    argvs = [["--problem", "next-value", "--method", "neat", "--run", name] for name in ("a", "b")]
    ran: list[str] = []

    def run(argv: list[str]) -> bool:
        ran.append(argv[-1])
        raise SystemExit(2)

    execute(argvs, console(), run)
    assert ran == ["a"]


def test_run_names_with_spaces_are_asked_again(tmp_path: Path) -> None:
    argvs = wizard(tmp_path, "next-value", "mlp", NEW_RUN, "dois nomes", "ok_name", "--prune", "open", RUN_NOW)
    assert argvs[0][argvs[0].index("--run") + 1] == "ok_name"


def test_invalid_numbers_are_asked_again(tmp_path: Path) -> None:
    argvs = wizard(tmp_path, "next-value", "mlp", NEW_RUN, ACCEPT_DEFAULT, "--prune", "minutes", "abc", "0", "2,5", RUN_NOW)
    assert argvs[0][-2:] == ["--minutes", "2.5"]


def test_every_method_has_option_and_duration_screens() -> None:
    from function_predictor.interactive import OPTION_SCREENS, DURATIONS
    from function_predictor.methods import METHODS

    assert set(OPTION_SCREENS) == set(METHODS.values()) == set(DURATIONS)
