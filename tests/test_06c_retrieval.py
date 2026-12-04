"""The player-retrieval script: the stages on synthetic passes, and the test lock."""

import csv
import dataclasses
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy.spatial.distance import cdist

from cylmix.decision import destination, retrieval_run
from cylmix.models import model_from_json
from cylmix.provenance import file_sha256
from cylmix.seeds import stream
from model_helpers import random_cyl, random_gmm4, random_hier, random_ind

ROOT = Path(__file__).resolve().parents[1]
# Matches per competition and split.
MATCHES = {"train": 6, "val": 3, "test": 3}
COMPETITIONS = (2, 11)
B1 = ("IND-3", "CYL-2", "HIERF-2", "HIERI-2", "GMM4-2")
B2 = ("IND-6", "CYL-4", "HIERF-4", "HIERI-4", "GMM4-5")
EQUAL_K = ("IND-2", "IND-4")
MODELS = (*B1, *B2, *EQUAL_K)
ROWS = (*MODELS, "heatmap", "random")
REPLICATES = ("IND-3", "CYL-2")
DIMENSION = {
    **{name: int(name.split("-")[1]) for name in MODELS},
    **{"HIERF-2": 6, "HIERI-2": 6, "HIERF-4": 12, "HIERI-4": 12, "heatmap": 192, "random": 5},
}
RANDOM = {
    "IND": random_ind,
    "CYL": random_cyl,
    "HIERF": random_hier,
    "HIERI": random_hier,
    "GMM4": random_gmm4,
}
# Eligibility of the toy project, and its resamples.
MIN_GALLERY, MIN_QUERY, RESAMPLES = 40, 15, 200
TOP_K = (1, 3, 5, 10)
METRICS = ("top1", "top3", "top5", "top10", "mrr")
LOG = "results/test_access_log.csv"
VECTORS = "data/scouting/retrieval/vectors"
TABLES = "results/tables/scouting/retrieval"
RESULTS = "results/scouting/retrieval"
LEAGUES = {2: "Premier League", 11: "La Liga"}
MASTER_SEED = 20261115


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _load_script("06c_retrieval")


def _git(repo, *arguments):
    # No hooks, no signing and no identity from the machine: the commit is self-contained.
    options = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    options += ["-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
    done = subprocess.run(
        ["git", "-C", str(repo), *options, *arguments], check=True, capture_output=True, text=True
    )
    return done.stdout.strip()


def _passes(rng):
    """Players with a style of their own: a start area and a direction.

    Players 1 to 7 play in competition 2 and players 8 to 14 in competition 11. Passes
    per match: 12 for most players; 2 for the players 6 and 13 (never enough passes);
    player 7 also makes 3 passes in each match of competition 11; player 14 does not
    play in the validation matches.
    """
    centre = {p: (rng.uniform(12, 93), rng.uniform(8, 60)) for p in range(1, 15)}
    direction = {p: rng.uniform(-np.pi, np.pi) for p in range(1, 15)}
    frames = []
    match_id = 100
    for split, per_competition in MATCHES.items():
        for competition in COMPETITIONS:
            for _ in range(per_competition):
                home = range(1, 8) if competition == 2 else range(8, 15)
                counts = {p: 2 if p in (6, 13) else 12 for p in home}
                if competition == 11:
                    counts[7] = 3
                if split == "val":
                    counts.pop(14, None)
                ids = np.repeat(list(counts), list(counts.values()))
                n = ids.size
                start = np.array([centre[p] for p in ids]) + rng.normal(scale=7.0, size=(n, 2))
                start = np.clip(start, [0.5, 0.5], [104.5, 67.5])
                theta = np.array([direction[p] for p in ids]) + rng.vonmises(0.0, 1.5, n)
                frames.append(
                    pd.DataFrame(
                        {
                            "match_id": match_id,
                            "competition_id": competition,
                            "player_id": ids,
                            "s_x": start[:, 0],
                            "s_y": start[:, 1],
                            "ell": np.log(rng.uniform(3, 30, n)),
                            "theta": np.arctan2(np.sin(theta), np.cos(theta)),
                            "split": split,
                        }
                    )
                )
                match_id += 1
    frame = pd.concat(frames, ignore_index=True)
    # The rows of one match and of one player are not next to each other in the file.
    frame = frame.iloc[rng.permutation(len(frame))].reset_index(drop=True)
    frame.insert(0, "event_id", [f"event-{i}" for i in range(len(frame))])
    frame["player_id"] = frame["player_id"].astype("Int64")
    frame.loc[frame.index % 41 == 0, "player_id"] = pd.NA
    return frame


def _configs(root):
    folder = root / "configs"
    folder.mkdir()

    def read(name):
        return yaml.safe_load((ROOT / "configs" / name).read_text())

    experiment = read("experiment.yaml")
    experiment["bootstrap"]["n_resamples"] = RESAMPLES
    families = ["IND", "CYL", "HIERF", "HIERI", "GMM4"]
    budgets = {
        "hier_children": 3,
        "gmm4_tolerance": 0.2,
        "budgets": {
            # IND-3: 2 + 3 * 11 = 35, CYL-2 and HIER-2: 1 + 2 * 17 = 35, GMM4-2: 29.
            "B1": {"q": 35, "K": dict(zip(families, [3, 2, 2, 2, 2], strict=True)), "gmm4_q": 29},
            "B2": {"q": 71, "K": dict(zip(families, [6, 4, 4, 4, 5], strict=True)), "gmm4_q": 74},
        },
        "equal_k_ablation": {"CYL": [2, 4], "IND": [2, 3, 4, 6]},
    }
    config = read("retrieval.yaml")
    config["eligibility"] = {"min_gallery_passes": MIN_GALLERY, "min_query_passes": MIN_QUERY}
    config["chunk_rows"] = 100
    config["distance_chunk_rows"] = 4
    config["random"].update(dimension=5, replicates=300)
    config["seed_sensitivity"]["models"] = list(REPLICATES)
    for name, content in [
        ("experiment.yaml", experiment),
        ("budgets.yaml", budgets),
        ("main_experiment.yaml", read("main_experiment.yaml")),
        ("retrieval.yaml", config),
    ]:
        (folder / name).write_text(yaml.safe_dump(content, sort_keys=False))
    return folder / "retrieval.yaml"


def _write_model(file, seed):
    family, K = file.stem.split("-")
    model = RANDOM[family](np.random.default_rng(seed), int(K))
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(model.to_json())


def make_workspace(root):
    """Synthetic passes, random models, second fits, configs and a git tree."""
    frame = _passes(np.random.default_rng(31))
    (root / "data" / "processed").mkdir(parents=True)
    frame.to_parquet(root / "data" / "processed" / "passes.parquet", index=False)
    config = _configs(root)
    for number, name in enumerate(MODELS):
        _write_model(root / "results" / "models" / f"{name}.json", 200 + number)
    for number, name in enumerate(REPLICATES):
        _write_model(root / "results" / "models" / "replicate" / f"{name}.json", 300 + number)

    # The configs and the models are in the commit; data and other results are not.
    (root / ".gitignore").write_text("data/\n")
    _git(root, "init", "-q")
    _git(root, "add", ".gitignore", "configs", "results/models")
    _git(root, "commit", "-q", "-m", "first")

    def run(stage, *extra):
        arguments = [stage, "--config", str(config), "--root", str(root), "--repo", str(root)]
        # The toy project stands for the repository of the code in the final stage.
        return script.main([*arguments, "--jobs", "1", *extra], code_repo=root)

    controls = retrieval_run.RetrievalControls.from_yaml(config)
    job = retrieval_run.Job(controls=controls, root=root, repo=root, config_file=config, jobs=1)
    return {"root": root, "run": run, "frame": frame, "config": config, "job": job}


@pytest.fixture
def workspace(tmp_path):
    return make_workspace(tmp_path)


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    """A workspace on which the stages ran one time on the validation split."""
    made = make_workspace(tmp_path_factory.mktemp("chain"))
    made["codes"] = {
        "vectors": made["run"]("vectors"),
        "retrieve": made["run"]("retrieve", "--split", "val"),
    }
    return made


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    """A workspace with the vectors of the open splits."""
    made = make_workspace(tmp_path_factory.mktemp("prepared"))
    assert made["run"]("vectors") == 0
    return made


@pytest.fixture
def ready(prepared, tmp_path):
    """A fresh copy of ``prepared``: each test of the lock scores its own copy."""
    root = tmp_path / "copy"
    subprocess.run(["cp", "-R", str(prepared["root"]), str(root)], check=True)
    config = root / "configs" / "retrieval.yaml"

    def run(stage, *extra):
        arguments = [stage, "--config", str(config), "--root", str(root), "--repo", str(root)]
        return script.main([*arguments, "--jobs", "1", *extra], code_repo=root)

    job = dataclasses.replace(prepared["job"], root=root, repo=root, config_file=config)
    return {**prepared, "root": root, "run": run, "config": config, "job": job}


def _log_rows(root):
    log = root / LOG
    if not log.exists():
        return []
    with log.open(newline="") as f:
        return list(csv.DictReader(f))


def _stored(root, name, split, group=""):
    folder = root / VECTORS / group
    with np.load(folder / f"{name}__{split}.npz") as data:
        arrays = {key: data[key] for key in data.files}
    return arrays, json.loads((folder / f"{name}__{split}.json").read_text())


def _model_file(root, name, group=""):
    return root / "results" / "models" / group / f"{name}.json"


def _by_hand(root, frame, name, split, group=""):
    """Style vectors of the players of a split, straight from the passes (a second path)."""
    rows = frame[(frame["split"] == split) & frame["player_id"].notna()]
    player = rows["player_id"].astype("int64").to_numpy()
    if name == "heatmap":
        i_x = np.minimum(np.floor(16 * rows["s_x"].to_numpy() / 105), 15).astype(int)
        i_y = np.minimum(np.floor(12 * rows["s_y"].to_numpy() / 68), 11).astype(int)
        values = np.zeros((len(rows), 192))
        values[np.arange(len(rows)), 12 * i_x + i_y] = 1.0
    else:
        model = model_from_json(_model_file(root, name, group).read_text())
        z, theta = rows[["s_x", "s_y", "ell"]].to_numpy(), rows["theta"].to_numpy()
        if name.startswith("HIER"):
            values = model.leaf_responsibilities(z, theta).reshape(len(rows), -1)
        else:
            values = model.responsibilities(z, theta)
    return pd.DataFrame(values).groupby(player).mean().sort_index()


def _eligible(frame, split):
    rows = frame[frame["player_id"].notna()]
    train = rows[rows["split"] == "train"].groupby("player_id").size()
    query = rows[rows["split"] == split].groupby("player_id").size()
    both = set(train[train >= MIN_GALLERY].index) & set(query[query >= MIN_QUERY].index)
    return np.array(sorted(int(p) for p in both))


def _ranks_by_hand(gallery, queries):
    """The rule of the SPEC as a loop over the players."""
    distance = cdist(queries, gallery, metric="cityblock")
    n = len(gallery)
    return np.array(
        [
            1 + sum(1 for g in range(n) if g != q and distance[q, g] <= distance[q, q])
            for q in range(n)
        ]
    )


def _hand_ranks(root, frame, name, split, players, group=""):
    gallery = _by_hand(root, frame, name, "train", group).loc[players].to_numpy()
    queries = _by_hand(root, frame, name, split, group).loc[players].to_numpy()
    return _ranks_by_hand(gallery, queries)


def _scores(ranks):
    return np.column_stack([*((ranks <= k).astype(float) for k in TOP_K), 1 / ranks])


def _replicates(values, *keys):
    """Resampled means by a loop over the drawn players."""
    rng = np.random.default_rng(stream(MASTER_SEED, "scouting-retrieval", *keys))
    drawn = rng.integers(0, len(values), size=(RESAMPLES, len(values)))
    return np.array([values[row].mean(axis=0) for row in drawn])


def _table(root, split, stem):
    return pd.read_csv(root / TABLES / split / f"{stem}.csv")


def _summary(root, split):
    return json.loads((root / RESULTS / split / "summary.json").read_text())


# ----- config --------------------------------------------------------------------------


def test_real_config_has_the_rules_of_the_spec():
    config = ROOT / "configs" / "retrieval.yaml"
    controls = retrieval_run.RetrievalControls.from_yaml(config)
    assert (controls.min_gallery_passes, controls.min_query_passes) == (300, 100)
    assert controls.top_k == (1, 3, 5, 10)
    assert (controls.gallery_split, controls.validation_split) == ("train", "val")
    assert controls.final_split == "test"
    assert controls.bootstrap_stream == "scouting-retrieval"
    assert controls.seed_keys == {"val": 1, "test": 2}
    assert controls.reference_family == "IND" and controls.extra_pairs == (("CYL", "GMM4"),)
    assert controls.random_stream == "scouting-retrieval-random"
    assert controls.random_replicates == 200 and controls.random_dimension == 16
    assert controls.replicate_models == (
        *("IND-6", "IND-12", "IND-24", "IND-48"),
        *("CYL-4", "CYL-8", "CYL-16", "CYL-32"),
    )
    assert controls.report["model"] == "CYL-16" and controls.report["n_matches"] == 20
    assert controls.report["n_components"] == 5
    # Per-player vectors and tables are results; nothing here is a per-pass file.
    assert controls.paths["vectors"] == "data/scouting/retrieval/vectors"
    assert controls.paths["team_weights"] == "results/scouting/weights"

    job = retrieval_run.Job(controls, ROOT, ROOT, config)
    assert int(job.bootstrap["n_resamples"]) == 5000 and job.bootstrap["interval_level"] == 0.95
    rows = job.rows()
    assert [(row.block, row.name) for row in rows] == [
        *(("B1", name) for name in ("IND-6", "CYL-4", "HIERF-4", "HIERI-4", "GMM4-5")),
        *(("B2", name) for name in ("IND-12", "CYL-8", "HIERF-8", "HIERI-8", "GMM4-10")),
        *(("B3", name) for name in ("IND-24", "CYL-16", "HIERF-16", "HIERI-16", "GMM4-19")),
        *(("B4", name) for name in ("IND-48", "CYL-32", "HIERF-32", "HIERI-32", "GMM4-38")),
        *(("equal K", name) for name in ("IND-4", "IND-8", "IND-16", "IND-32")),
        ("reference", "heatmap"),
        ("reference", "random"),
    ]
    assert sum(row.kind == "model" for row in rows) == 24
    pairs = retrieval_run._pairs(job, {row.name for row in rows})
    by_comparison = pd.DataFrame(pairs).groupby("comparison", sort=False).size().to_dict()
    assert by_comparison == {
        retrieval_run.WITHIN_BUDGET: 16,
        retrieval_run.EXTRA_PAIR: 4,
        retrieval_run.VS_HEATMAP: 24,
        retrieval_run.EQUAL_K: 4,
    }
    assert {"model": "CYL-16", "reference": "IND-24"}.items() <= pairs[8].items()
    # The supplement at equal K comes last, so the pairs of the budgets keep their place.
    assert [(p["budget"], p["model"], p["reference"]) for p in pairs[-4:]] == [
        ("equal K", f"CYL-{K}", f"IND-{K}") for K in (4, 8, 16, 32)
    ]
    sources = job.sources()
    assert len(sources) == 24 + 1 + 8
    assert sources[-1].model_file == ROOT / "results/models/replicate/CYL-32.json"
    assert job.leagues == {2: "Premier League", 11: "La Liga", 12: "Serie A", 7: "Ligue 1"}


def test_controls_refuse_settings_that_cannot_work():
    config = yaml.safe_load((ROOT / "configs" / "retrieval.yaml").read_text())
    for change, message in [
        ({"top_k": [1, 1]}, "different positive integers"),
        ({"paired_metrics": ["top2"]}, "not metrics of the tables"),
        ({"gallery_split": "val"}, "cannot be a query split"),
        ({"chunk_rows": 0}, "chunk sizes"),
        ({"random": {**config["random"], "replicates": 1}}, "at least 2 draws"),
        ({"bootstrap": {"stream": "x", "seed_keys": {"val": 1, "test": 1}}}, "same bootstrap"),
    ]:
        with pytest.raises(ValueError, match=message):
            retrieval_run.RetrievalControls.from_mapping({**config, **change})


# ----- vectors -------------------------------------------------------------------------


def test_every_stage_ends_well(chain):
    assert chain["codes"] == {"vectors": 0, "retrieve": 0}
    assert _log_rows(chain["root"]) == []
    assert not list((chain["root"] / "results").rglob("*test*"))


@pytest.mark.parametrize("split", ["train", "val"])
def test_player_list_has_the_pass_counts_of_the_split(chain, split):
    frame = chain["frame"]
    rows = frame[(frame["split"] == split) & frame["player_id"].notna()]
    listed = pd.read_csv(chain["root"] / VECTORS / f"players__{split}.csv")
    assert list(listed.columns) == [
        "player_id",
        "n_passes",
        "n_passes_competition_2",
        "n_passes_competition_11",
    ]
    counts = rows.groupby("player_id").size().sort_index()
    np.testing.assert_array_equal(listed["player_id"], counts.index.to_numpy())
    np.testing.assert_array_equal(listed["n_passes"], counts.to_numpy())
    for competition in COMPETITIONS:
        part = rows[rows["competition_id"] == competition].groupby("player_id").size()
        expected = part.reindex(counts.index, fill_value=0).to_numpy()
        np.testing.assert_array_equal(listed[f"n_passes_competition_{competition}"], expected)
    # Player 14 does not play in the validation matches.
    assert (14 in set(listed["player_id"])) == (split == "train")


@pytest.mark.parametrize("split", ["train", "val"])
def test_saved_vectors_are_the_mean_responsibilities_of_each_player(chain, split):
    root, frame = chain["root"], chain["frame"]
    listed = pd.read_csv(root / VECTORS / f"players__{split}.csv")
    n_all = int((frame["split"] == split).sum())
    for name, group in [*((name, "") for name in (*MODELS, "heatmap"))] + [
        (name, "replicate") for name in REPLICATES
    ]:
        arrays, record = _stored(root, name, split, group)
        expected = _by_hand(root, frame, name, split, group)
        np.testing.assert_array_equal(arrays["player_id"], expected.index.to_numpy())
        np.testing.assert_array_equal(arrays["player_id"], listed["player_id"])
        np.testing.assert_array_equal(arrays["n_passes"], listed["n_passes"])
        assert arrays["vectors"].shape == (len(listed), DIMENSION[name])
        np.testing.assert_allclose(arrays["vectors"], expected.to_numpy(), rtol=0, atol=1e-12)
        np.testing.assert_allclose(arrays["vectors"].sum(axis=1), 1.0, rtol=0, atol=1e-12)

        assert record["name"] == name and record["group"] == group and record["split"] == split
        assert record["dimension"] == DIMENSION[name] and record["n_players"] == len(listed)
        assert record["n_passes"] == int(listed["n_passes"].sum())
        assert record["n_passes_without_player"] == n_all - record["n_passes"] > 0
        assert record["max_row_sum_error"] <= 1e-9
        assert record["passes_sha256"] == file_sha256(root / "data/processed/passes.parquet")
        if name == "heatmap":
            assert record["model_file"] is None and record["model_sha256"] is None
        else:
            file = _model_file(root, name, group)
            assert record["model_file"] == str(file.relative_to(root))
            assert record["model_sha256"] == file_sha256(file)
        assert record["master_seed"] == MASTER_SEED and record["final"] is False
        assert record["git_commit"] == _git(root, "rev-parse", "HEAD")
        assert record["config"]["sha256"] == file_sha256(chain["config"])


def test_second_fits_have_other_vectors_than_the_main_fits(chain):
    for name in REPLICATES:
        main, _ = _stored(chain["root"], name, "val")
        second, _ = _stored(chain["root"], name, "val", "replicate")
        assert main["vectors"].shape == second["vectors"].shape
        assert np.abs(main["vectors"] - second["vectors"]).max() > 1e-3


def test_a_finished_vector_file_is_skipped_and_a_stale_one_is_made_again(workspace, capsys):
    root, run = workspace["root"], workspace["run"]
    assert run("vectors", "--split", "train", "--only", "CYL-2", "heatmap") == 0
    out = capsys.readouterr().out.splitlines()
    assert out == [
        "CYL-2 (train): done",
        "heatmap (train): done",
        "replicate/CYL-2 (train): done",
    ]
    before, _ = _stored(root, "CYL-2", "train")
    assert run("vectors", "--split", "train", "--only", "CYL-2", "heatmap") == 0
    assert set(capsys.readouterr().out.splitlines()) == {
        "CYL-2 (train): skipped",
        "heatmap (train): skipped",
        "replicate/CYL-2 (train): skipped",
    }
    # Another model in the file: the vectors of the main fit are made again.
    _write_model(_model_file(root, "CYL-2"), 999)
    assert run("vectors", "--split", "train", "--only", "CYL-2", "heatmap") == 0
    out = capsys.readouterr().out.splitlines()
    assert "CYL-2 (train): done" in out and "heatmap (train): skipped" in out
    after, record = _stored(root, "CYL-2", "train")
    assert np.abs(after["vectors"] - before["vectors"]).max() > 1e-3
    assert record["model_sha256"] == file_sha256(_model_file(root, "CYL-2"))
    # A name that is not a row of the table.
    assert run("vectors", "--split", "train", "--only", "CYL-3") == 1


def test_a_missing_model_file_is_reported(workspace, capsys):
    root, run = workspace["root"], workspace["run"]
    _model_file(root, "GMM4-5").unlink()
    assert run("vectors", "--split", "val") == 1
    out = capsys.readouterr().out.splitlines()
    assert "GMM4-5 (val): missing input" in out and "GMM4-2 (val): done" in out
    assert not (root / VECTORS / "GMM4-5__val.npz").exists()


# ----- retrieval -----------------------------------------------------------------------


def test_eligible_players_and_their_leagues(chain):
    root, frame = chain["root"], chain["frame"]
    players = pd.read_csv(root / RESULTS / "val" / "eligible_players.csv")
    eligible = _eligible(frame, "val")
    # 6 and 13: too few passes; 14: no validation pass.
    np.testing.assert_array_equal(eligible, [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12])
    np.testing.assert_array_equal(players["player_id"], eligible)
    # Player 7 has passes in both competitions, most of them in competition 2.
    np.testing.assert_array_equal(players["league_competition_id"], [2] * 6 + [11] * 5)
    assert players["league"].tolist() == ["Premier League"] * 6 + ["La Liga"] * 5
    rows = frame[frame["player_id"].notna()]
    for split in ("train", "val"):
        counts = rows[rows["split"] == split].groupby("player_id").size()
        np.testing.assert_array_equal(players[f"n_passes_{split}"], counts.loc[eligible])
    seven = rows[(rows["split"] == "train") & (rows["player_id"] == 7)]
    assert seven["competition_id"].nunique() == 2

    record = _summary(root, "val")["eligibility"]
    assert record["n_eligible"] == 11 and record["n_players_train"] == 14
    assert record["n_players_val"] == 13
    assert record["n_enough_passes_train"] == 12 and record["n_enough_passes_val"] == 11
    assert record["n_eligible_per_league"] == {"Premier League": 6, "La Liga": 5}
    assert record["n_eligible_with_a_league_tie"] == 0
    # League of most of the passes of each split, by a second path.
    most = {
        split: rows[rows["split"] == split]
        .groupby("player_id")["competition_id"]
        .agg(lambda ids: ids.value_counts().sort_index().idxmax())
        .loc[eligible]
        for split in ("train", "val")
    }
    moved = int((most["train"].to_numpy() != most["val"].to_numpy()).sum())
    assert record["n_eligible_with_another_league_in_val"] == moved
    note = (root / TABLES / "val" / "by_league.tex").read_text()
    assert "league of most of his train passes" in note
    assert f"another league: {moved} of the 11 players" in note


def test_ranks_and_levels_by_a_second_path(chain):
    root, frame = chain["root"], chain["frame"]
    eligible = _eligible(frame, "val")
    ranks = pd.read_csv(root / RESULTS / "val" / "ranks.csv")
    assert list(ranks.columns) == ["player_id", *ROWS]
    np.testing.assert_array_equal(ranks["player_id"], eligible)
    table = _table(root, "val", "retrieval")
    assert table["row"].tolist() == list(ROWS)
    assert table["block"].tolist() == ["B1"] * 5 + ["B2"] * 5 + ["equal K"] * 2 + ["reference"] * 2
    assert (table["pool"] == "all").all() and (table["n_players"] == 11).all()
    by_row = table.set_index("row")
    assert by_row.loc["CYL-4", ["family", "K", "q", "dimension"]].tolist() == ["CYL", 4, 71, 4]
    assert by_row.loc["GMM4-5", "q"] == 74 and by_row.loc["HIERI-2", "dimension"] == 6
    assert by_row.loc["heatmap", "dimension"] == 192 and pd.isna(by_row.loc["heatmap", "K"])

    for name in (*MODELS, "heatmap"):
        expected = _hand_ranks(root, frame, name, "val", eligible)
        np.testing.assert_array_equal(ranks[name], expected)
        scores = _scores(expected)
        replicates = _replicates(scores, 1)
        for i, metric in enumerate(METRICS):
            row = by_row.loc[name]
            assert row[metric] == pytest.approx(scores[:, i].mean(), abs=1e-12)
            lower, upper = np.quantile(replicates[:, i], [0.025, 0.975])
            assert row[f"{metric}_lower"] == pytest.approx(lower, abs=1e-12)
            assert row[f"{metric}_upper"] == pytest.approx(upper, abs=1e-12)
    # The players have a style, so the models find them far more often than chance.
    assert by_row.loc["heatmap", "mrr"] > 0.5 and by_row.loc["IND-6", "mrr"] > 0.3


def _random_draws(n, replicates, players=None):
    """Metrics of each draw of the random control, by a loop (a second path)."""
    values = []
    for r in range(replicates):
        rng = np.random.default_rng(stream(MASTER_SEED, "scouting-retrieval-random", 1, r))
        gallery = rng.dirichlet(np.ones(5), size=n)
        queries = rng.dirichlet(np.ones(5), size=n)
        if players is not None:
            gallery, queries = gallery[players], queries[players]
        values.append(_scores(_ranks_by_hand(gallery, queries)).mean(axis=0))
    return np.array(values)


def test_random_row_is_the_mean_over_the_draws(chain):
    root = chain["root"]
    n = 11
    rng = np.random.default_rng(stream(MASTER_SEED, "scouting-retrieval-random", 1, 0))
    gallery = rng.dirichlet(np.ones(5), size=n)
    queries = rng.dirichlet(np.ones(5), size=n)
    # The file of the ranks holds the first draw.
    ranks = pd.read_csv(root / RESULTS / "val" / "ranks.csv")
    np.testing.assert_array_equal(ranks["random"], _ranks_by_hand(gallery, queries))

    draws = _random_draws(n, 300)
    np.testing.assert_allclose(draws[0], _scores(ranks["random"].to_numpy()).mean(axis=0))
    table = _table(root, "val", "retrieval").set_index("row")
    row = table.loc["random"]
    for i, metric in enumerate(METRICS):
        assert row[metric] == pytest.approx(draws[:, i].mean(), abs=1e-12)
        error = draws[:, i].std(ddof=1) / np.sqrt(300)
        assert row[f"{metric}_se"] == pytest.approx(error, abs=1e-12)
        # A mean over draws has no bootstrap interval; the other rows have no standard error.
        assert pd.isna(row[f"{metric}_lower"]) and pd.isna(row[f"{metric}_upper"])
        assert table.drop(index="random")[f"{metric}_se"].isna().all()
        assert table.drop(index="random")[f"{metric}_lower"].notna().all()
    assert row["n_players"] == n and row["dimension"] == 5

    # The pool of a league takes its players out of the same draws.
    by_league = _table(root, "val", "by_league")
    for league, players in [("Premier League", np.arange(6)), ("La Liga", np.arange(6, 11))]:
        rows = by_league[by_league["pool"] == league].set_index("row")
        part = _random_draws(n, 300, players)
        assert rows.loc["random", "n_players"] == len(players)
        assert pd.isna(rows.loc["random", "mrr_lower"])
        for i, metric in enumerate(METRICS):
            assert rows.loc["random", metric] == pytest.approx(part[:, i].mean(), abs=1e-12)
            error = part[:, i].std(ddof=1) / np.sqrt(300)
            assert rows.loc["random", f"{metric}_se"] == pytest.approx(error, abs=1e-12)

    summary = _summary(root, "val")
    assert summary["random_row"]["replicates"] == 300
    assert summary["random_row"]["stream"] == "scouting-retrieval-random"
    assert summary["random_row"]["seed_keys"] == [1, "r"]
    text = (root / TABLES / "val" / "retrieval.tex").read_text()
    line = next(line for line in text.splitlines() if "random vectors & 5" in line)
    assert line.count("\\pm") == len(METRICS) and "[" not in line
    assert f"${100 * row['top1']:.2f} \\pm {100 * row['top1_se']:.2f}$" in line
    assert f"${row['mrr']:.4f} \\pm {row['mrr_se']:.4f}$" in line
    assert "mean over 300 independent draws" in text and "standard error" in text
    league_text = (root / TABLES / "val" / "by_league.tex").read_text()
    assert "mean over 300 draws" in league_text


def test_random_control_and_the_checks_of_the_summary(chain):
    root = chain["root"]
    n = 11
    summary = _summary(root, "val")
    check = summary["random_control"]
    harmonic = sum(1 / r for r in range(1, n + 1)) / n
    chance = {**{f"top{k}": min(k, n) / n for k in TOP_K}, "mrr": harmonic}
    assert check["passed"] is True and check["replicates"] == 300 and check["dimension"] == 5
    assert summary["chance"] == {metric: pytest.approx(value) for metric, value in chance.items()}
    # The check is made on the draws of the table row.
    draws = _random_draws(n, 300)
    row = _table(root, "val", "retrieval").set_index("row").loc["random"]
    for i, metric in enumerate(METRICS):
        assert check[metric]["chance"] == pytest.approx(chance[metric])
        assert check[metric]["mean"] == pytest.approx(draws[:, i].mean(), abs=1e-12)
        assert check[metric]["mean"] == pytest.approx(row[metric], abs=1e-15)
        assert check[metric]["standard_error"] == pytest.approx(row[f"{metric}_se"], abs=1e-15)
        gap = abs(check[metric]["mean"] - check[metric]["chance"])
        assert gap <= 4 * check[metric]["standard_error"] and check[metric]["inside"] is True
    for metric in ("top1", "mrr"):
        assert check[metric]["standard_error"] < 0.1 * check[metric]["chance"]
    text = (root / TABLES / "val" / "retrieval.tex").read_text()
    assert f"Top-1 {100 / n:.2f}%" in text and f"MRR {harmonic:.4f}" in text

    assert set(summary["gallery_against_itself_top1"]) == set(ROWS)
    assert set(summary["gallery_against_itself_top1"].values()) == {1.0}
    assert summary["not_scored"] == {}
    assert summary["gallery_split"] == "train" and summary["query_split"] == "val"
    assert summary["master_seed"] == MASTER_SEED and summary["final"] is False
    assert summary["git_commit"] == _git(root, "rev-parse", "HEAD")
    assert summary["config"]["sha256"] == file_sha256(chain["config"])
    boot = summary["bootstrap"]
    assert boot["n_resamples"] == RESAMPLES and boot["level"] == 0.95
    assert boot["pools"]["all"]["seed_keys"] == [1] and boot["pools"]["all"]["n_players"] == 11
    assert boot["pools"]["La Liga"]["seed_keys"] == [1, 11]
    seed = stream(MASTER_SEED, "scouting-retrieval", 1, 11)
    assert boot["pools"]["La Liga"]["seed_spawn_key"] == [int(k) for k in seed.spawn_key]
    assert len(summary["rows"]) == len(ROWS)


def test_paired_differences_by_a_second_path(chain):
    root, frame = chain["root"], chain["frame"]
    eligible = _eligible(frame, "val")
    table = _table(root, "val", "paired")
    assert (table["pool"] == "all").all() and (table["n_players"] == 11).all()
    pairs = table[table["metric"] == "mrr"]
    listed = list(zip(pairs["comparison"], pairs["model"], pairs["reference"], strict=True))
    within, extra, heat, equal = (
        retrieval_run.WITHIN_BUDGET,
        retrieval_run.EXTRA_PAIR,
        retrieval_run.VS_HEATMAP,
        retrieval_run.EQUAL_K,
    )
    assert listed == [
        *((within, name, "IND-3") for name in B1[1:]),
        *((within, name, "IND-6") for name in B2[1:]),
        (extra, "CYL-2", "GMM4-2"),
        (extra, "CYL-4", "GMM4-5"),
        *((heat, name, "heatmap") for name in MODELS),
        (equal, "CYL-2", "IND-2"),
        (equal, "CYL-4", "IND-4"),
    ]
    assert set(table["metric"]) == set(METRICS)
    budget = pairs.set_index(["model", "reference"])["budget"]
    assert budget[("CYL-4", "IND-6")] == "B2" and pd.isna(budget[("IND-2", "heatmap")])

    for model, reference in [("CYL-4", "IND-6"), ("CYL-2", "GMM4-2"), ("HIERF-4", "heatmap")]:
        a = _scores(_hand_ranks(root, frame, model, "val", eligible))
        b = _scores(_hand_ranks(root, frame, reference, "val", eligible))
        replicates = _replicates(a, 1) - _replicates(b, 1)
        rows = table[(table["model"] == model) & (table["reference"] == reference)]
        rows = rows.set_index("metric")
        for i, metric in enumerate(METRICS):
            row = rows.loc[metric]
            assert row["model_value"] == pytest.approx(a[:, i].mean(), abs=1e-12)
            assert row["reference_value"] == pytest.approx(b[:, i].mean(), abs=1e-12)
            assert row["difference"] == pytest.approx((a[:, i] - b[:, i]).mean(), abs=1e-12)
            lower, upper = np.quantile(replicates[:, i], [0.025, 0.975])
            assert row["lower"] == pytest.approx(lower, abs=1e-12)
            assert row["upper"] == pytest.approx(upper, abs=1e-12)
            where = "above 0" if lower > 0 else "below 0" if upper < 0 else "contains 0"
            assert row["interval"] == where


def test_equal_k_pairs_are_a_supplement_block_of_the_paired_table(chain):
    root, frame = chain["root"], chain["frame"]
    eligible = _eligible(frame, "val")
    table = _table(root, "val", "paired")
    block = table[table["comparison"] == retrieval_run.EQUAL_K]
    # The last rows of the file, apart from the pairs at an equal budget.
    assert block.index.tolist() == table.index[-len(block) :].tolist()
    assert (block["budget"] == "equal K").all() and (block["pool"] == "all").all()
    assert not (table.drop(index=block.index)["budget"] == "equal K").any()
    assert block["metric"].tolist() == [*METRICS, *METRICS]
    assert block["model"].tolist() == ["CYL-2"] * 5 + ["CYL-4"] * 5
    assert block["reference"].tolist() == ["IND-2"] * 5 + ["IND-4"] * 5
    # The same K, so not the same number of parameters.
    levels = _table(root, "val", "retrieval").set_index("row")
    assert levels.loc["CYL-4", "K"] == levels.loc["IND-4", "K"]
    assert levels.loc["CYL-4", "q"] > levels.loc["IND-4", "q"]

    for K in (2, 4):
        a = _scores(_hand_ranks(root, frame, f"CYL-{K}", "val", eligible))
        b = _scores(_hand_ranks(root, frame, f"IND-{K}", "val", eligible))
        # The draws of the players are those of every other pair of the table.
        replicates = _replicates(a, 1) - _replicates(b, 1)
        rows = block[block["model"] == f"CYL-{K}"].set_index("metric")
        for i, metric in enumerate(METRICS):
            row = rows.loc[metric]
            assert row["model_value"] == pytest.approx(a[:, i].mean(), abs=1e-12)
            assert row["reference_value"] == pytest.approx(b[:, i].mean(), abs=1e-12)
            assert row["difference"] == pytest.approx((a[:, i] - b[:, i]).mean(), abs=1e-12)
            lower, upper = np.quantile(replicates[:, i], [0.025, 0.975])
            assert row["lower"] == pytest.approx(lower, abs=1e-12)
            assert row["upper"] == pytest.approx(upper, abs=1e-12)

    text = (root / TABLES / "val" / "paired.tex").read_text()
    lines = text.splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith("equal K & CYL-2 & IND-2 &"))
    assert lines[first + 1].startswith("equal K & CYL-4 & IND-4 &")
    # Its own group, after the pairs with the zone heat map.
    assert "\\midrule" in lines[first - 1] and "zone heat map" in lines[first - 2]
    assert "'equal K' (supplement)" in text and "more parameters than the" in text


def test_league_pools_by_a_second_path(chain):
    root, frame = chain["root"], chain["frame"]
    eligible = _eligible(frame, "val")
    table = _table(root, "val", "by_league")
    assert table["pool"].tolist() == ["Premier League"] * len(ROWS) + ["La Liga"] * len(ROWS)
    for competition, players in [(2, eligible[:6]), (11, eligible[6:])]:
        rows = table[table["pool"] == LEAGUES[competition]].set_index("row")
        assert (rows["n_players"] == len(players)).all()
        for name in ("CYL-4", "HIERI-4", "heatmap"):
            # The gallery of a league holds the players of the league only.
            scores = _scores(_hand_ranks(root, frame, name, "val", players))
            replicates = _replicates(scores, 1, competition)
            for i, metric in enumerate(METRICS):
                assert rows.loc[name, metric] == pytest.approx(scores[:, i].mean(), abs=1e-12)
                lower, upper = np.quantile(replicates[:, i], [0.025, 0.975])
                assert rows.loc[name, f"{metric}_lower"] == pytest.approx(lower, abs=1e-12)
                assert rows.loc[name, f"{metric}_upper"] == pytest.approx(upper, abs=1e-12)


def test_seed_sensitivity_by_a_second_path(chain):
    root, frame = chain["root"], chain["frame"]
    eligible = _eligible(frame, "val")
    table = _table(root, "val", "seed_sensitivity")
    assert table["model"].tolist() == list(REPLICATES)
    spread = _summary(root, "val")["seed_sensitivity_spread"]
    differences = {metric: [] for metric in METRICS}
    for name in REPLICATES:
        row = table.set_index("model").loc[name]
        main = _scores(_hand_ranks(root, frame, name, "val", eligible))
        second = _scores(_hand_ranks(root, frame, name, "val", eligible, "replicate"))
        replicates = _replicates(second - main, 1)
        assert row["dimension"] == DIMENSION[name] and row["n_players"] == 11
        for i, metric in enumerate(METRICS):
            assert row[f"{metric}_main"] == pytest.approx(main[:, i].mean(), abs=1e-12)
            assert row[f"{metric}_second"] == pytest.approx(second[:, i].mean(), abs=1e-12)
            difference = (second[:, i] - main[:, i]).mean()
            assert row[f"{metric}_difference"] == pytest.approx(difference, abs=1e-12)
            lower, upper = np.quantile(replicates[:, i], [0.025, 0.975])
            assert row[f"{metric}_lower"] == pytest.approx(lower, abs=1e-12)
            assert row[f"{metric}_upper"] == pytest.approx(upper, abs=1e-12)
            differences[metric].append(difference)
    for metric in METRICS:
        largest = np.abs(differences[metric]).max()
        assert spread[metric]["max_abs_difference"] == pytest.approx(largest, abs=1e-12)


def test_tables_are_written_as_csv_and_latex(chain):
    root = chain["root"]
    folder = root / TABLES / "val"
    stems = ("retrieval", "paired", "by_league", "seed_sensitivity")
    assert sorted(file.name for file in folder.iterdir()) == sorted(
        [*(f"{stem}.{suffix}" for stem in stems for suffix in ("csv", "tex")), "metadata.json"]
    )
    text = (folder / "retrieval.tex").read_text()
    assert "N = 11 in one pool of all leagues" in text
    assert "Block & Vector & dim & $N$ & Top-1 & Top-3 & Top-5 & Top-10 & MRR \\\\" in text
    assert "reference & zone heat map & 192 & 11 &" in text
    assert "reference & random vectors & 5 & 11 & $" in text
    assert text.count("\\midrule") == 4
    paired = (folder / "paired.tex").read_text()
    assert "B2 & CYL-4 & IND-6 & $" in paired and " & IND-2 & zone heat map & $" in paired
    assert "Premier League & CYL-4 & 4 & 6 &" in (folder / "by_league.tex").read_text()
    assert "IND-3 & 3 & 11 &" in (folder / "seed_sensitivity.tex").read_text()
    metadata = json.loads((folder / "metadata.json").read_text())
    assert metadata["n_eligible"] == 11 and metadata["query_split"] == "val"
    assert metadata["tables"] == [
        f"{TABLES}/val/{stem}.{suffix}" for stem in stems for suffix in ("csv", "tex")
    ]
    assert metadata["git_commit"] == _git(root, "rev-parse", "HEAD")


def test_the_tables_need_only_the_saved_vectors(chain, tmp_path, monkeypatch):
    # A copy without the pass rows: the hash of the table is all that is read from it.
    root = tmp_path / "copy"
    subprocess.run(["cp", "-R", str(chain["root"]), str(root)], check=True)

    def no_read(*arguments, **keywords):
        raise AssertionError("the stage 'retrieve' read the pass table")

    monkeypatch.setattr(retrieval_run, "read_split", no_read)
    config = root / "configs" / "retrieval.yaml"
    before = _table(root, "val", "retrieval")
    (root / TABLES / "val" / "retrieval.csv").unlink()
    arguments = ["retrieve", "--config", str(config), "--root", str(root), "--repo", str(root)]
    assert script.main(arguments) == 0
    pd.testing.assert_frame_equal(_table(root, "val", "retrieval"), before)


def test_missing_or_stale_vectors_are_reported_and_left_out(prepared, tmp_path, capsys):
    root = tmp_path / "copy"
    subprocess.run(["cp", "-R", str(prepared["root"]), str(root)], check=True)
    config = root / "configs" / "retrieval.yaml"
    arguments = ["retrieve", "--config", str(config), "--root", str(root), "--repo", str(root)]
    (root / VECTORS / "GMM4-5__val.npz").unlink()
    # The model file of IND-3 changes after its vectors were made.
    _write_model(_model_file(root, "IND-3"), 998)
    capsys.readouterr()
    assert script.main(arguments) == 1
    out = capsys.readouterr().out.splitlines()
    assert "GMM4-5: missing input" in out and "IND-3: missing input" in out
    assert "CYL-4: done" in out and "replicate/IND-3: missing input" in out
    table = _table(root, "val", "retrieval")
    assert table["row"].tolist() == [n for n in ROWS if n not in ("GMM4-5", "IND-3")]
    paired = _table(root, "val", "paired")
    assert not {"GMM4-5", "IND-3"} & (set(paired["model"]) | set(paired["reference"]))
    assert set(_summary(root, "val")["not_scored"]) == {"GMM4-5", "IND-3", "replicate/IND-3"}
    assert _table(root, "val", "seed_sensitivity")["model"].tolist() == ["CYL-2"]


def test_retrieve_needs_the_vectors_stage_and_another_split_than_the_gallery(workspace, caplog):
    assert workspace["run"]("retrieve", "--split", "val") == 1
    assert workspace["run"]("retrieve", "--split", "train") == 1
    errors = [record.getMessage() for record in caplog.records if record.levelname == "ERROR"]
    assert "run the stage 'vectors'" in errors[0] and "another split" in errors[1]


# ----- the lock ------------------------------------------------------------------------


@pytest.mark.parametrize("stage", ["vectors", "retrieve"])
def test_the_test_split_is_refused_outside_the_final_stage(prepared, stage, caplog):
    root = prepared["root"]
    assert prepared["run"](stage, "--split", "test") == 1
    errors = [record.getMessage() for record in caplog.records if record.levelname == "ERROR"]
    assert len(errors) == 1 and "locked" in errors[0]
    assert _log_rows(root) == []
    assert not list((root / "results").rglob("*test*"))


def test_stages_without_a_split_refuse_the_option(workspace):
    for arguments in (["final", "--split", "val"], ["report", "--split", "val"]):
        with pytest.raises(SystemExit):
            workspace["run"](*arguments)
    with pytest.raises(SystemExit):
        workspace["run"]("retrieve", "--only", "CYL-2")


def test_final_refuses_a_repository_that_is_not_the_one_of_the_code(ready, caplog):
    root, config = ready["root"], ready["config"]
    # The command line has no way to name the toy project as the repository of the
    # code: the tree is clean, but the code that runs is not in it.
    arguments = ["final", "--config", str(config), "--root", str(root), "--repo", str(root)]
    assert script.main(arguments) == 1
    errors = [record.getMessage() for record in caplog.records if record.levelname == "ERROR"]
    assert len(errors) == 1 and "the repository of the running code" in errors[0]
    job = dataclasses.replace(ready["job"], final=True)
    with pytest.raises(destination.StageError, match="repository of the running code"):
        retrieval_run.stage_final(job)
    with pytest.raises(destination.StageError, match="root .* is another folder"):
        retrieval_run.stage_final(dataclasses.replace(job, root=root / "data"), code_repo=root)
    with pytest.raises(destination.StageError, match="is not the one of the code"):
        retrieval_run.stage_final(job, code_repo=root / "data")
    assert _log_rows(root) == []
    assert not list((root / "results").rglob("*test*"))


def test_final_needs_a_clean_tree_and_every_model(ready):
    root, run = ready["root"], ready["run"]
    with (root / "configs" / "budgets.yaml").open("a") as f:
        f.write("# a change\n")
    assert run("final") == 1
    _git(root, "checkout", "configs/budgets.yaml")
    # A code file that git does not track is not part of the commit either.
    (root / "configs" / "new.yaml").write_text("a: 1\n")
    assert run("final") == 1
    (root / "configs" / "new.yaml").unlink()
    # A model file is not there (the tree is clean again after the commit).
    _git(root, "rm", "-q", "results/models/HIERI-4.json")
    _git(root, "commit", "-q", "-m", "without one model")
    assert run("final") == 1
    assert _log_rows(root) == []
    assert not list((root / "results").rglob("*test*"))


def test_final_scores_the_test_split_one_time(ready, capsys):
    root, run, frame = ready["root"], ready["run"], ready["frame"]
    commit = _git(root, "rev-parse", "HEAD")
    train_before = {
        file.name: file.stat().st_mtime_ns for file in (root / VECTORS).glob("*__train.npz")
    }
    assert len(train_before) == len(MODELS) + 1
    capsys.readouterr()
    assert run("final") == 0
    out = capsys.readouterr().out.splitlines()
    assert "vectors of CYL-4 (train): skipped" in out and "vectors of CYL-4 (test): done" in out

    # The read of the pass table, then one row per vector file, each before it is made.
    rows = _log_rows(root)
    test_rows = frame[(frame["split"] == "test") & frame["player_id"].notna()]
    assert [row["output"] for row in rows] == [
        f"{VECTORS}/players__test.csv",
        *(f"{VECTORS}/{name}__test.npz" for name in (*MODELS, "heatmap")),
    ]
    assert all(row["split"] == "test" and row["git_commit"] == commit for row in rows)
    assert rows[0]["n_passes"] == str(int((frame["split"] == "test").sum()))
    assert all(row["n_passes"] == str(len(test_rows)) for row in rows[1:])
    by_output = {row["output"]: row for row in rows}
    row = by_output[f"{VECTORS}/HIERF-4__test.npz"]
    assert row["model_file"] == "results/models/HIERF-4.json"
    assert row["model_sha256"] == file_sha256(root / row["model_file"])
    assert by_output[f"{VECTORS}/heatmap__test.npz"]["model_file"] == ""
    assert rows[0]["model_file"] == ""

    # The training vectors are those of the development; no second fit on the test split.
    assert train_before == {
        file.name: file.stat().st_mtime_ns for file in (root / VECTORS).glob("*__train.npz")
    }
    assert not list((root / VECTORS / "replicate").glob("*__test.*"))
    _, record = _stored(root, "CYL-4", "test")
    assert record["final"] is True and record["git_commit"] == commit
    assert record["git_dirty"] is False and record["git_untracked_code"] == []

    # The tables of train against test, without the seed sensitivity.
    folder = root / TABLES / "test"
    stems = ("retrieval", "paired", "by_league")
    assert sorted(file.name for file in folder.iterdir()) == sorted(
        [*(f"{stem}.{suffix}" for stem in stems for suffix in ("csv", "tex")), "metadata.json"]
    )
    eligible = _eligible(frame, "test")
    # Player 14 plays in the test matches.
    np.testing.assert_array_equal(eligible, [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 14])
    ranks = pd.read_csv(root / RESULTS / "test" / "ranks.csv")
    table = _table(root, "test", "retrieval").set_index("row")
    for name in ("CYL-4", "GMM4-5", "HIERF-2", "heatmap"):
        expected = _hand_ranks(root, frame, name, "test", eligible)
        np.testing.assert_array_equal(ranks[name], expected)
        scores = _scores(expected)
        # The test split has its own seed key.
        replicates = _replicates(scores, 2)
        assert table.loc[name, "mrr"] == pytest.approx(scores[:, -1].mean(), abs=1e-12)
        lower, upper = np.quantile(replicates[:, -1], [0.025, 0.975])
        assert table.loc[name, "mrr_lower"] == pytest.approx(lower, abs=1e-12)
        assert table.loc[name, "mrr_upper"] == pytest.approx(upper, abs=1e-12)
    summary = _summary(root, "test")
    assert summary["final"] is True and summary["seed_sensitivity_spread"] is None
    assert summary["query_split"] == "test" and summary["eligibility"]["n_eligible"] == 12

    final = json.loads((root / RESULTS / "test" / "final.json").read_text())
    assert final["split"] == "test" and final["resumed"] is False
    assert final["tables_git_commit"] == commit and final["git_commit"] == commit
    assert final["states"]["vectors of GMM4-5 (test)"] == "done"
    assert final["access_log_state"] == destination.LOG_NEW

    # A second run is refused and reads nothing.
    assert run("final") == 1
    assert _log_rows(root) == rows
    # The stages of the development still refuse the split.
    assert run("retrieve", "--split", "test") == 1
    assert run("vectors", "--split", "test") == 1
    assert _log_rows(root) == rows


def test_final_goes_on_after_a_run_that_did_not_end(ready, monkeypatch):
    root, run = ready["root"], ready["run"]
    real = retrieval_run.stage_retrieve

    def broken(job, split):
        raise destination.StageError("stopped")

    monkeypatch.setattr(retrieval_run, "stage_retrieve", broken)
    assert run("final") == 1
    rows = _log_rows(root)
    assert len(rows) == 1 + len(MODELS) + 1
    assert not (root / RESULTS / "test" / "final.json").exists()
    made = {file.name: file.stat().st_mtime_ns for file in (root / VECTORS).glob("*__test.npz")}

    monkeypatch.setattr(retrieval_run, "stage_retrieve", real)
    assert run("final") == 0
    # No vector of the locked split is made again and the split is not read again.
    assert _log_rows(root) == rows
    assert made == {
        file.name: file.stat().st_mtime_ns for file in (root / VECTORS).glob("*__test.npz")
    }
    final = json.loads((root / RESULTS / "test" / "final.json").read_text())
    assert final["resumed"] is True
    assert final["states"]["vectors of CYL-4 (test)"] == "refused"
    assert len(final["outputs_logged_before_this_run"]) == len(rows)


def _stopped_final(ready, monkeypatch):
    """A final run that made every vector file and stopped before the tables."""

    def broken(job, split):
        raise destination.StageError("stopped")

    monkeypatch.setattr(retrieval_run, "stage_retrieve", broken)
    assert ready["run"]("final") == 1
    monkeypatch.undo()
    return _log_rows(ready["root"])


def _errors(caplog):
    return [record.getMessage() for record in caplog.records if record.levelname == "ERROR"]


def test_a_logged_vector_file_that_is_gone_is_not_made_again(ready, monkeypatch, caplog):
    root, run = ready["root"], ready["run"]
    rows = _stopped_final(ready, monkeypatch)
    (root / VECTORS / "CYL-4__test.npz").unlink()
    caplog.clear()
    assert run("final") == 1
    # The run stops before the split is read, and it names the file.
    errors = _errors(caplog)
    assert len(errors) == 1 and "CYL-4__test.npz of the locked split test" in errors[0]
    assert "not computed a second time" in errors[0]
    assert _log_rows(root) == rows
    assert not (root / VECTORS / "CYL-4__test.npz").exists()
    assert not (root / RESULTS / "test" / "final.json").exists()


def test_a_vector_file_without_its_record_stops_the_final_run(ready, monkeypatch, caplog):
    root, run = ready["root"], ready["run"]
    rows = _stopped_final(ready, monkeypatch)
    array = root / VECTORS / "HIERF-2__test.npz"
    before = array.stat().st_mtime_ns
    array.with_suffix(".json").unlink()
    caplog.clear()
    assert run("final") == 1
    errors = _errors(caplog)
    assert len(errors) == 1 and "HIERF-2__test.npz of the locked split test" in errors[0]
    assert "its record HIERF-2__test.json" in errors[0]
    assert _log_rows(root) == rows and array.stat().st_mtime_ns == before
    assert not array.with_suffix(".json").exists()
    assert not (root / RESULTS / "test" / "final.json").exists()


def test_final_goes_on_from_a_run_that_stopped_between_the_two_renames(ready, monkeypatch):
    root, run = ready["root"], ready["run"]
    rows = _stopped_final(ready, monkeypatch)
    # The state between the two renames: the record, and the array under its partial name.
    array = root / VECTORS / "GMM4-5__test.npz"
    partial = retrieval_run.partial_file(array)
    assert partial.name == "GMM4-5__test.partial.npz"
    stored, record = _stored(root, "GMM4-5", "test")
    assert record["arrays"]["sha256"] == file_sha256(array)
    array.rename(partial)
    assert run("final") == 0
    # The finished array got its name; nothing was read or computed again.
    assert _log_rows(root) == rows and not partial.exists()
    again, _ = _stored(root, "GMM4-5", "test")
    np.testing.assert_array_equal(again["vectors"], stored["vectors"])
    final = json.loads((root / RESULTS / "test" / "final.json").read_text())
    assert final["resumed"] is True
    assert final["states"]["vectors of GMM4-5 (test)"] == "refused"


def test_a_partial_array_that_is_not_the_one_of_the_record_is_not_used(ready, monkeypatch, caplog):
    root, run = ready["root"], ready["run"]
    rows = _stopped_final(ready, monkeypatch)
    array = root / VECTORS / "IND-6__test.npz"
    partial = retrieval_run.partial_file(array)
    array.unlink()
    # The vectors of another model under the partial name.
    partial.write_bytes((root / VECTORS / "CYL-4__test.npz").read_bytes())
    caplog.clear()
    assert run("final") == 1
    assert "IND-6__test.npz of the locked split test" in _errors(caplog)[0]
    assert _log_rows(root) == rows and not array.exists() and partial.exists()
