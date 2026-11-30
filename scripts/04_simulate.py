"""Build the synthetic pass tables of the simulation rehearsal (SPEC section 9).

    uv run python scripts/04_simulate.py

Reads the fitted generator models from the folder ``generator_models`` of
``configs/simulation.yaml`` (fits of ``scripts/03_fit.py`` with the controls of the file
``numerics`` of that config) and the sizes and seed streams from the same config. For
every generator and seed index it writes ``data/sim/<generator>/seed<k>/passes.parquet``
with a ``manifest.json``, and it copies the model of each generator to
``results/models/sim/<generator>/TRUE.json``.
A summary of all sets goes to ``results/models/sim/sets.json``.

In each table the training samples have ``split = "train"`` and the held-out samples have
``split = "val"``, so the fitting and the scoring scripts read them like the real table.
"""

import argparse
import json
import logging
from pathlib import Path

from cylmix.config import load_config
from cylmix.simulate import SimulationControls, build_sets

ROOT = Path(__file__).resolve().parents[1]
SUMMARY_NAME = "sets.json"
SUMMARY_KEYS = [
    "generator",
    "seed_index",
    "source_model_file",
    "source_model_sha256",
    "seed_streams",
    "draws",
    "passes_file",
    "passes_sha256",
    "git_commit",
    "git_dirty",
    "git_untracked_code",
]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "simulation.yaml")
    parser.add_argument("--experiment", type=Path, default=ROOT / "configs" / "experiment.yaml")
    parser.add_argument(
        "--models-dir",
        type=Path,
        help="folder of the generator models (default: generator_models of the config)",
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "sim")
    parser.add_argument("--true-dir", type=Path, default=ROOT / "results" / "models" / "sim")
    parser.add_argument("--generators", nargs="*", help="names of generators (default: all)")
    parser.add_argument("--seeds", type=int, nargs="*", help="seed indices (default: all)")
    parser.add_argument("--seed", type=int, help="master seed (default: the one of the config)")
    parser.add_argument("--repo", type=Path, default=ROOT, help="git repository of the code")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    controls = SimulationControls.from_yaml(args.config)
    master_seed = (
        args.seed if args.seed is not None else load_config(args.experiment)["master_seed"]
    )
    models_dir = args.models_dir or ROOT / load_config(args.config)["generator_models"]
    manifests = build_sets(
        controls,
        int(master_seed),
        models_dir=models_dir,
        data_dir=args.data_dir,
        true_dir=args.true_dir,
        config_file=args.config,
        repo=args.repo,
        generators=args.generators,
        seed_indices=args.seeds,
    )
    if args.generators is None and args.seeds is None:
        # The summary describes the complete collection, so a partial run leaves it alone.
        summary = {
            "master_seed": int(master_seed),
            "n_train": controls.n_train,
            "n_held_out": controls.n_held_out,
            "passes_per_match": controls.passes_per_match,
            "sets": [{key: manifest[key] for key in SUMMARY_KEYS} for manifest in manifests],
        }
        args.true_dir.mkdir(parents=True, exist_ok=True)
        (args.true_dir / SUMMARY_NAME).write_text(json.dumps(summary, indent=1) + "\n")
    logging.info("%d synthetic sets written under %s", len(manifests), args.data_dir)


if __name__ == "__main__":
    main()
