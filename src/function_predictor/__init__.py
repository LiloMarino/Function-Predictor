from pathlib import Path

# O pacote é instalado em modo editável (uv sync), então a raiz do repositório
# fica sempre dois níveis acima deste arquivo: src/function_predictor/__init__.py.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config" / "neat.cfg"
PRESETS_DIR = PROJECT_ROOT / "config" / "presets"
RUNS_DIR = PROJECT_ROOT / "runs"
