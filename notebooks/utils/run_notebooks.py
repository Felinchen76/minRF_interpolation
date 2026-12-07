"""Run notebooks one after another in the current environment.

Meant for re-running the evaluation (04, 05, 06) in one go, for example from
Colab: every notebook is executed top to bottom with `jupyter nbconvert` and, by
default, saved back with its fresh outputs.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Sequence

EVALUATION_NOTEBOOKS = (
    "04_evaluation_setup.ipynb",
    "05_main_evaluation.ipynb",
    "06_robustness_evaluation.ipynb",
)


def build_command(notebook_path: Path, save: bool, output_dir: Path | None = None) -> list[str]:
    command = [
        sys.executable, "-m", "jupyter", "nbconvert",
        "--to", "notebook", "--execute",
        "--ExecutePreprocessor.timeout=-1",
    ]
    if save:
        command.append("--inplace")
    else:
        command.extend(["--output-dir", str(output_dir), "--output", notebook_path.name])
    command.append(str(notebook_path))
    return command


def run_notebooks(
    notebook_dir: str | Path,
    names: Sequence[str] = EVALUATION_NOTEBOOKS,
    save: bool = True,
    output_dir: str | Path | None = None,
) -> None:
    """Execute the notebooks in order and stop at the first failure.

    With `save=True` the executed notebooks replace the originals; otherwise
    the executed copies are written to `output_dir`. All names are checked
    before anything runs.
    """
    notebook_dir = Path(notebook_dir)
    paths = [notebook_dir / name for name in names]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Notebooks not found: {', '.join(missing)}")
    if not save and output_dir is None:
        raise ValueError("output_dir is required when save=False")

    for path in paths:
        print(f"Running {path.name} ...", flush=True)
        subprocess.run(
            build_command(path, save, Path(output_dir) if output_dir else None),
            check=True,
            cwd=notebook_dir.parent,
        )
        print(f"Finished {path.name}", flush=True)
