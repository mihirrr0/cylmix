"""Synthetic passes of the simulation rehearsal (SPEC section 9).

A generator is a fitted model and a rule: sample from the model, and for a feasible-only
generator keep a sample only if it is in the feasible set of SPEC section 6 (start on the
pitch, end on the pitch, r >= 1 m). The true density of a feasible-only generator is the
model conditioned on that set.

One replicate is a table of training and held-out passes with the columns that the
fitting and the scoring scripts read. Its passes are grouped in synthetic matches of a
fixed size, all in one synthetic competition, so that the match bootstrap runs on it as
on the real data.

Split labels. The training samples have ``split = "train"`` and the held-out samples have
``split = "val"``. The labels ``test`` and ``external`` are reserved for the locked real
data: a read of them needs the final-scoring switch and adds a row to the test access
log. Synthetic held-out data must not do that, so they use the label of the open split.
"""

import json
import logging
import operator
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cylmix.config import load_config
from cylmix.data.split import TRAIN, VAL
from cylmix.models import model_from_json
from cylmix.pitch import is_feasible
from cylmix.provenance import file_sha256, git_state, shown
from cylmix.seeds import stream

logger = logging.getLogger(__name__)

TRAIN_LABEL = TRAIN
HELD_OUT_LABEL = VAL
SPLIT_LABEL_NOTE = (
    "Held-out samples have the split label 'val'. The labels 'test' and 'external' are "
    "reserved for the locked real data and a read of them is written to the test access "
    "log. Synthetic data must not do that."
)
TRUE_MODEL_NAME = "TRUE.json"
PASSES_NAME = "passes.parquet"
MANIFEST_NAME = "manifest.json"
COLUMNS: tuple[str, ...] = (
    "event_id",
    "match_id",
    "competition_id",
    "split",
    "s_x",
    "s_y",
    "e_x",
    "e_y",
    "r",
    "ell",
    "theta",
    "component",
)


@dataclass(frozen=True)
class Generator:
    """One generator: samples of the model file ``<model>.json``.

    ``key`` is its integer in the seed streams. ``feasible_only`` keeps only the samples
    in the feasible set.
    """

    name: str
    model: str
    key: int
    feasible_only: bool


@dataclass(frozen=True)
class SimulationControls:
    """Sizes and seed streams of the simulation, read from the config file."""

    generators: tuple[Generator, ...]
    n_seeds: int
    n_train: int
    n_held_out: int
    passes_per_match: int
    competition_id: int
    train_stream: str
    held_out_stream: str
    rejection_block: int

    def __post_init__(self) -> None:
        for name in ("n_seeds", "n_train", "n_held_out", "passes_per_match", "rejection_block"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1, got {getattr(self, name)}")
        for name in ("n_train", "n_held_out"):
            if getattr(self, name) % self.passes_per_match:
                raise ValueError(
                    f"{name} = {getattr(self, name)} is not a multiple of the match size "
                    f"{self.passes_per_match}"
                )
        if self.train_stream == self.held_out_stream:
            raise ValueError("the training and the held-out draws need two seed streams")
        keys = [generator.key for generator in self.generators]
        names = [generator.name for generator in self.generators]
        if len(set(keys)) != len(keys) or len(set(names)) != len(names):
            raise ValueError("the generators need distinct names and distinct keys")

    @classmethod
    def from_mapping(cls, simulation: Mapping[str, Any]) -> "SimulationControls":
        """Build the controls from the content of the simulation config."""
        generators = tuple(
            Generator(
                name=str(name),
                model=str(entry["model"]),
                key=operator.index(entry["key"]),
                feasible_only=bool(entry["feasible_only"]),
            )
            for name, entry in simulation["generators"].items()
        )
        return cls(
            generators=generators,
            n_seeds=int(simulation["n_seeds"]),
            n_train=int(simulation["n_train"]),
            n_held_out=int(simulation["n_held_out"]),
            passes_per_match=int(simulation["passes_per_match"]),
            competition_id=int(simulation["competition_id"]),
            train_stream=str(simulation["seed_streams"]["train"]),
            held_out_stream=str(simulation["seed_streams"]["held_out"]),
            rejection_block=int(simulation["rejection_block"]),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SimulationControls":
        """Read the simulation config file."""
        return cls.from_mapping(load_config(path))

    def generator(self, name: str) -> Generator:
        """The generator with this name."""
        for generator in self.generators:
            if generator.name == name:
                return generator
        known = [generator.name for generator in self.generators]
        raise ValueError(f"unknown generator {name!r}, expected one of {known}")


@dataclass(frozen=True)
class Draw:
    """Samples of one generator: ``z`` (n, 3), ``theta`` (n,) and the component labels.

    ``n_draws`` is the number of samples taken from the model and ``n_feasible`` the number
    of them in the feasible set. Without the feasible-only rule all draws are kept, so
    ``n_draws = n``. With the rule the draws come in blocks, the last block is cut when
    n feasible samples are there, and both counts are over all blocks that were drawn.
    """

    z: np.ndarray
    theta: np.ndarray
    labels: np.ndarray
    n_draws: int
    n_feasible: int


def draw_passes(
    model: Any,
    n: int,
    rng: np.random.Generator,
    *,
    feasible_only: bool = False,
    block: int = 100_000,
) -> Draw:
    """Draw ``n`` passes from ``model``, or ``n`` feasible passes by rejection.

    Rejection: draw blocks of ``block`` samples from the one stream ``rng``, keep the
    samples with ``pitch.is_feasible`` (the exact set, no slack) in the order of the
    draws, and stop when ``n`` are kept. The kept samples are then independent draws from
    the model conditioned on the feasible set. A block without one feasible sample raises
    ``ValueError``: the feasible mass of such a model is too small for this sampler.
    """
    if not feasible_only:
        z, theta, labels = model.sample(n, rng)
        n_feasible = int(is_feasible(z[:, :2], z[:, 2], theta).sum())
        return Draw(z, theta, labels, n_draws=n, n_feasible=n_feasible)
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    n_draws = n_feasible = n_kept = 0
    while n_kept < n:
        z, theta, labels = model.sample(block, rng)
        feasible = np.flatnonzero(is_feasible(z[:, :2], z[:, 2], theta))
        if feasible.size == 0:
            raise ValueError(f"no feasible sample in a block of {block} draws")
        n_draws += block
        n_feasible += int(feasible.size)
        take = feasible[: n - n_kept]
        n_kept += int(take.size)
        parts.append((z[take], theta[take], labels[take]))
    return Draw(
        z=np.concatenate([part[0] for part in parts]),
        theta=np.concatenate([part[1] for part in parts]),
        labels=np.concatenate([part[2] for part in parts]),
        n_draws=n_draws,
        n_feasible=n_feasible,
    )


def replicate_seeds(
    master_seed: int, generator: Generator, seed_index: int, controls: SimulationControls
) -> tuple[np.random.SeedSequence, np.random.SeedSequence]:
    """Seed sequences of the training and of the held-out draws of one replicate.

    Two named streams with the keys (generator key, seed index): independent of each
    other and of every other replicate and generator.
    """
    keys = (generator.key, operator.index(seed_index))
    return (
        stream(master_seed, controls.train_stream, *keys),
        stream(master_seed, controls.held_out_stream, *keys),
    )


def _table(draw: Draw, split: str, first_row: int, stem: str, controls: SimulationControls):
    """Pass table of one draw. Rows and matches are numbered from ``first_row``."""
    n = draw.theta.shape[0]
    rows = first_row + np.arange(n)
    # The same end point as in ``pitch.is_feasible``: e = s + r u(theta) with r = exp(ell).
    r = np.exp(draw.z[:, 2])
    return pd.DataFrame(
        {
            "event_id": stem + pd.Series(rows).astype(str).str.zfill(7),
            "match_id": 1 + rows // controls.passes_per_match,
            "competition_id": np.full(n, controls.competition_id, dtype=np.int64),
            "split": split,
            "s_x": draw.z[:, 0],
            "s_y": draw.z[:, 1],
            "e_x": draw.z[:, 0] + r * np.cos(draw.theta),
            "e_y": draw.z[:, 1] + r * np.sin(draw.theta),
            "r": r,
            "ell": draw.z[:, 2],
            "theta": draw.theta,
            "component": draw.labels.astype(np.int16),
        }
    )


def _draw_record(draw: Draw, feasible_only: bool) -> dict[str, Any]:
    return {
        "n_kept": int(draw.theta.shape[0]),
        "n_draws": draw.n_draws,
        "n_feasible": draw.n_feasible,
        # Only a feasible-only generator rejects draws.
        "acceptance_rate": draw.n_feasible / draw.n_draws if feasible_only else None,
    }


def _seed_record(seed: np.random.SeedSequence, name: str, keys: Sequence[int]) -> dict[str, Any]:
    return {
        "name": name,
        "keys": [int(key) for key in keys],
        "entropy": int(seed.entropy),
        "spawn_key": [int(key) for key in seed.spawn_key],
    }


def simulate_replicate(
    model: Any,
    generator: Generator,
    seed_index: int,
    controls: SimulationControls,
    master_seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Pass table of one replicate of one generator, and the record of its draws.

    Training rows come first, then the held-out rows. Match ids count from 1: the
    training matches first, then the held-out matches, each with ``passes_per_match``
    passes. The column ``component`` is the mixture component that made the pass.
    """
    train_seed, held_out_seed = replicate_seeds(master_seed, generator, seed_index, controls)
    options = {"feasible_only": generator.feasible_only, "block": controls.rejection_block}
    train = draw_passes(model, controls.n_train, np.random.default_rng(train_seed), **options)
    held_out = draw_passes(
        model, controls.n_held_out, np.random.default_rng(held_out_seed), **options
    )
    stem = f"{generator.name}-seed{seed_index}-"
    frame = pd.concat(
        [
            _table(train, TRAIN_LABEL, 0, stem, controls),
            _table(held_out, HELD_OUT_LABEL, controls.n_train, stem, controls),
        ],
        ignore_index=True,
    )[list(COLUMNS)]
    keys = (generator.key, int(seed_index))
    record = {
        "generator": generator.name,
        "seed_index": int(seed_index),
        "source_model": generator.model,
        "feasible_only": generator.feasible_only,
        "master_seed": int(master_seed),
        "seed_streams": {
            "train": _seed_record(train_seed, controls.train_stream, keys),
            "held_out": _seed_record(held_out_seed, controls.held_out_stream, keys),
        },
        "n_train": controls.n_train,
        "n_held_out": controls.n_held_out,
        "passes_per_match": controls.passes_per_match,
        "n_train_matches": controls.n_train // controls.passes_per_match,
        "n_held_out_matches": controls.n_held_out // controls.passes_per_match,
        "competition_id": controls.competition_id,
        "split_labels": {"train": TRAIN_LABEL, "held_out": HELD_OUT_LABEL},
        "split_label_note": SPLIT_LABEL_NOTE,
        "draws": {
            "train": _draw_record(train, generator.feasible_only),
            "held_out": _draw_record(held_out, generator.feasible_only),
        },
        "columns": list(COLUMNS),
    }
    return frame, record


def build_sets(
    controls: SimulationControls,
    master_seed: int,
    *,
    models_dir: str | Path,
    data_dir: str | Path,
    true_dir: str | Path,
    config_file: str | Path,
    repo: str | Path,
    generators: Sequence[str] | None = None,
    seed_indices: Sequence[int] | None = None,
) -> list[dict[str, Any]]:
    """Write the synthetic sets of the chosen generators and seed indices (default: all).

    Per replicate: ``<data_dir>/<generator>/seed<k>/passes.parquet`` and ``manifest.json``
    next to it. Per generator: a copy of its model file at
    ``<true_dir>/<generator>/TRUE.json``. For a feasible-only generator this file is the
    model before the conditioning: the true density is this model conditioned on the
    feasible set. Returns the manifests.
    """
    chosen = [controls.generator(name) for name in generators or ()] or list(controls.generators)
    indices = list(range(controls.n_seeds)) if seed_indices is None else list(seed_indices)
    for index in indices:
        if not 0 <= index < controls.n_seeds:
            raise ValueError(f"seed index {index} is outside 0..{controls.n_seeds - 1}")
    code = git_state(repo)
    manifests: list[dict[str, Any]] = []
    for generator in chosen:
        source = Path(models_dir) / f"{generator.model}.json"
        source_sha256 = file_sha256(source)
        model = model_from_json(source.read_text())
        true_file = Path(true_dir) / generator.name / TRUE_MODEL_NAME
        true_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, true_file)
        for index in indices:
            frame, record = simulate_replicate(model, generator, index, controls, master_seed)
            folder = Path(data_dir) / generator.name / f"seed{index}"
            folder.mkdir(parents=True, exist_ok=True)
            passes_file = folder / PASSES_NAME
            frame.to_parquet(passes_file, index=False)
            manifest = {
                **record,
                "source_model_file": shown(source, repo),
                "source_model_sha256": source_sha256,
                "true_model_file": shown(true_file, repo),
                "true_density": (
                    "the model of true_model_file conditioned on the feasible set"
                    if generator.feasible_only
                    else "the model of true_model_file"
                ),
                "passes_file": shown(passes_file, repo),
                "passes_sha256": file_sha256(passes_file),
                "config": {"simulation": shown(config_file, repo), **asdict(controls)},
                **code,
            }
            (folder / MANIFEST_NAME).write_text(json.dumps(manifest, indent=1) + "\n")
            logger.info(
                "%s seed %d: %d + %d passes, %d + %d draws, written to %s",
                generator.name,
                index,
                controls.n_train,
                controls.n_held_out,
                record["draws"]["train"]["n_draws"],
                record["draws"]["held_out"]["n_draws"],
                passes_file,
            )
            manifests.append(manifest)
    return manifests
