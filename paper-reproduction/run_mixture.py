#!/usr/bin/env python3
"""Execute the paper mixture notebook source without a Jupyter installation.

The default action is a full experiment. --check only reads and compiles source.
Scientific source is executed unchanged through notebook cell 27; only the date
used to select its output directory is replaced with a fresh run label.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import sys
import traceback
import uuid


NOTEBOOKS = {
    "force-matching": "sampling-from-gaussian-mixture_current_paper_SM_local_R1_hyperParameterSearch.ipynb",
    "cd1": "sampling-from-gaussian-mixture_current_paper_CD1_R1.ipynb",
}
LAST_CELL = 27
SETTINGS = (
    "Temp", "N", "N_osc", "n_samples", "weights", "means", "covs",
    "connectivity", "params_initial", "params_names", "constraint_indices",
    "training_method", "CD1_dt", "CD1_num_noise_samples", "learning_rate",
    "n_time_steps", "t_forward", "sigma_forward", "exponential_time_pts",
    "forward_time_pts", "n_epochs", "batch_size", "window_size", "tolerance",
    "patience", "use_smoothed_params", "n_trajectories", "atol", "rtol",
    "dt0", "t0", "t1", "fraction_of_trajectories_to_run", "output_dir",
    "plot_folder", "final_plots_folder", "optimization_plots_folder",
)
PACKAGES = ("jax", "jaxlib", "diffrax", "equinox", "optax", "numpy", "scipy", "matplotlib")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def serialize(value):
    """Convert the small scalar/array settings without importing NumPy."""
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (tuple, list)):
        return [serialize(item) for item in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    return str(value)


def write_metadata(path: Path, record: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=NOTEBOOKS)
    parser.add_argument("--check", action="store_true", help="compile and list source cells; no scientific imports, execution, or writes")
    parser.add_argument("--run-label", help="fresh output date label, e.g. 2026_12_31_reproduction_cd1; existing labels are refused")
    args = parser.parse_args()

    repository = Path(__file__).resolve().parent.parent
    notebook_directory = repository / "physical-diffusion-models" / "notebooks"
    notebook_path = notebook_directory / NOTEBOOKS[args.method]
    notebook_bytes = notebook_path.read_bytes()
    notebook = json.loads(notebook_bytes)
    if len(notebook.get("cells", [])) <= LAST_CELL:
        parser.error(f"Notebook has fewer than {LAST_CELL + 1} cells: {notebook_path}")
    cells = []
    for index, cell in enumerate(notebook["cells"][:LAST_CELL + 1]):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell.get("source", []))
        compiled = compile(source, f"{notebook_path}::cell_{index}", "exec")
        cells.append((index, source, compiled))
    if not cells or cells[-1][0] != LAST_CELL:
        parser.error("Expected the six-panel plotting code in cell 27; audit the changed notebook before running")

    label = args.run_label
    if label is None:
        stamp = datetime.now(timezone.utc)
        label = f"{stamp:%Y_%m_%d}_reproduction_{args.method.replace('-', '_')}_{stamp:%H%M%S}_{uuid.uuid4().hex[:8]}"
    if not re.fullmatch(r"\d{4}_\d{2}_\d{2}_reproduction(?:_[A-Za-z0-9_-]+)?", label):
        parser.error("--run-label must be YYYY_MM_DD_reproduction with an optional underscore suffix; paths are not accepted")
    try:
        datetime.strptime(label[:10], "%Y_%m_%d")
    except ValueError as error:
        parser.error(str(error))
    run_root = repository / "physical-diffusion-models" / "out" / label

    print(f"Notebook: {notebook_path}")
    print(f"Notebook SHA-256: {sha256(notebook_bytes)}")
    for index, source, _ in cells:
        first_line = next((line.strip() for line in source.splitlines() if line.strip()), "(empty)")
        print(f"Cell {index:2d}: {first_line}")
    print(f"Run directory: {run_root}")
    if args.check:
        print(f"CHECK PASSED: compiled {len(cells)} code cells through cell {LAST_CELL}; nothing executed or written.")
        return 0

    # Reserve a new date tree atomically. Every notebook cache path lies below it.
    # Even a failed earlier run must be assigned a new label before trying again.
    try:
        run_root.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Refusing existing output tree: {run_root}; choose a new --run-label")

    print("Historical behavior is preserved: the optimizer's early-stop baseline remains infinite; see mixture-figures.md.", file=sys.stderr)
    if args.method == "cd1":
        print("CD1 keeps its original equilibrium cache filename mismatch; this fresh run cannot load an older cache.", file=sys.stderr)
    else:
        print("Force matching uses a fresh cache tree so random-key advancement follows a complete uncached run.", file=sys.stderr)
    print("This is a full training and sampling run. Exact agreement across numerical environments is not guaranteed.", file=sys.stderr)

    (run_root / "source_notebook.ipynb").write_bytes(notebook_bytes)
    numerical_sources = repository / "physical-diffusion-models" / "physical_diffusion_fns"
    source_hashes = {
        str(path.relative_to(repository)): sha256(path.read_bytes())
        for path in sorted(numerical_sources.glob("*.py"))
    }
    package_versions = {}
    for package in PACKAGES:
        try:
            package_versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            package_versions[package] = None
    record = {
        "status": "running",
        "method": args.method,
        "started_at_utc": utc_now(),
        "run_label": label,
        "notebook_path": str(notebook_path.relative_to(repository)),
        "notebook_sha256": sha256(notebook_bytes),
        "executor_sha256": sha256(Path(__file__).read_bytes()),
        "executed_cell_indices": [index for index, _, _ in cells],
        "cell_source_sha256": {str(index): sha256(source.encode()) for index, source, _ in cells},
        "library_source_sha256": source_hashes,
        "python_version": sys.version,
        "platform": platform.platform(),
        "package_versions": package_versions,
        "master_seed": 0,
        "output_date_override_only": True,
        "fresh_cache_tree": True,
        "last_completed_cell": None,
    }
    metadata_path = run_root / "run_metadata.json"
    write_metadata(metadata_path, record)

    class RunTimestamp:
        def strftime(self, format_string):
            if format_string != "%Y_%m_%d":
                raise ValueError("Unexpected notebook date format; review the executor override")
            return label

    class RunClock:
        @staticmethod
        def now():
            return RunTimestamp()

    namespace = {"__name__": "__main__", "__file__": str(notebook_path)}
    old_directory = Path.cwd()
    os.environ["MPLBACKEND"] = "Agg"
    try:
        os.chdir(notebook_directory)
        for index, _, compiled in cells:
            print(f"\nExecuting notebook cell {index} ...", flush=True)
            exec(compiled, namespace)
            # Cell 0 imports datetime. The date is used only for output naming.
            namespace["datetime"] = RunClock
            record["last_completed_cell"] = index
            write_metadata(metadata_path, record)

        artifacts = run_root / "reproduction_artifacts"
        artifacts.mkdir()
        saved_arrays = {}
        for variable, filename in (
            ("params_history_all_t", "params_history.npy"),
            ("final_states", "reverse_final_states.npy"),
            ("sde_samples_direct", "equilibrium_samples.npy"),
        ):
            value = namespace[variable]
            destination = artifacts / filename
            namespace["jnp"].save(destination, value)
            saved_arrays[variable] = {
                "path": str(destination.relative_to(run_root)),
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "sha256": sha256(destination.read_bytes()),
            }
        record["saved_arrays"] = saved_arrays
        record["settings_at_end"] = {name: serialize(namespace[name]) for name in SETTINGS if name in namespace}
        record["settings_note"] = "t1 and dt0 are final namespace values after the equilibrium cell; reverse values are in the unchanged source notebook."
        record["jax_devices"] = [str(device) for device in namespace["jax"].devices()]
        record["status"] = "complete"
        record["finished_at_utc"] = utc_now()
        write_metadata(metadata_path, record)
        print(f"\nCompleted. Preserve this entire output directory: {run_root}")
        return 0
    except BaseException:
        record["status"] = "failed"
        record["finished_at_utc"] = utc_now()
        record["error"] = traceback.format_exc()
        write_metadata(metadata_path, record)
        raise
    finally:
        os.chdir(old_directory)


if __name__ == "__main__":
    raise SystemExit(main())
