from __future__ import annotations

import os
import shutil
from pathlib import Path


def find_repository_root(start: str | Path | None = None) -> Path:
    start_path = Path(start or Path.cwd()).resolve()
    repository_name = "minRF_interpolation"
    candidates = [start_path, start_path / repository_name]
    candidates.extend(
        candidate
        for parent in start_path.parents
        for candidate in (parent, parent / repository_name)
    )
    candidates.extend(
        (Path("/content/minRF_interpolation"), Path("/content/minrf/minRF_interpolation"))
    )

    for candidate in candidates:
        if (candidate / "api" / "flow_model_api.py").is_file():
            return candidate

    raise FileNotFoundError(
        "Could not locate the minRF_interpolation repository. "
        "Run notebooks/00_colab_setup.ipynb first."
    )


def find_checkpoint_directory(
    repository_root: str | Path,
    run_directory: str = "fmnist_d2d_runs",
) -> Path:
    repository_root = Path(repository_root).resolve()
    candidates = [
        repository_root / "assets" / run_directory,
    ]
    runtime_root = os.environ.get("MINRF_RUNTIME_ROOT")
    if runtime_root:
        candidates.append(Path(runtime_root) / "assets" / run_directory)
    candidates.append(repository_root.parent / "assets" / run_directory)
    candidates.extend(
        parent / "minrf" / "assets" / run_directory
        for parent in (repository_root.parent, repository_root.parent.parent)
    )

    seen: set[Path] = set()
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate in seen:
            continue
        seen.add(candidate)
        if any(candidate.glob("*_checkpoint_best.pt")):
            return candidate

    return candidates[0].resolve()


def link_persistent_directory(persistent_dir: str | Path, link_path: str | Path) -> Path:
    """Make `link_path` a symlink to `persistent_dir` (e.g. a mounted Google Drive folder).

    Existing content at `link_path` is moved into `persistent_dir` first and
    never overwrites files that are already there. Calling it again with the
    same arguments changes nothing.
    """
    persistent_dir = Path(persistent_dir)
    link_path = Path(link_path)
    persistent_dir.mkdir(parents=True, exist_ok=True)

    if link_path.is_symlink():
        if link_path.resolve() == persistent_dir.resolve():
            return link_path
        raise FileExistsError(f"{link_path} already links to {link_path.resolve()}")

    if link_path.exists():
        if not link_path.is_dir():
            raise FileExistsError(f"{link_path} exists and is not a directory")
        for item in link_path.iterdir():
            destination = persistent_dir / item.name
            if not destination.exists():
                shutil.move(str(item), str(destination))
        shutil.rmtree(link_path)

    link_path.parent.mkdir(parents=True, exist_ok=True)
    link_path.symlink_to(persistent_dir, target_is_directory=True)
    return link_path
