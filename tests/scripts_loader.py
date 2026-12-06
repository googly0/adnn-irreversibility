"""Import a numbered script (scripts/NN_name.py) as a module for tests."""
import importlib.util
from pathlib import Path


def load_script(stem: str):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{stem}.py"
    spec = importlib.util.spec_from_file_location(f"script_{stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
