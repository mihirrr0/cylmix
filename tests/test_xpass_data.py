"""Class data of the pass-completion model: class split, prior, label shuffle, files."""

import inspect
import json
import subprocess
import zlib

import numpy as np
import pandas as pd
import pytest

from cylmix.data.split import TRAIN
from cylmix.decision import xpass_data
from cylmix.decision.xpass_data import (
    CLASS_COLUMNS,
    CLASS_LABELS,
    ClassDataPaths,
    add_replicates,
    build_class_data,
    class_data_problems,
    class_file,
    class_tables,
    completion_prior,
    event_ids_sha256,
    fit_stream_keys,
    group_replicate,
    labels,
    load_training_passes,
    manifest_entries,
    permuted_labels,
    replicate_group,
    shuffled_passes,
    write_class_files,
)
from cylmix.fitting import load_training_arrays
from cylmix.provenance import file_sha256

MASTER_SEED = 20261115
N_TRAIN = 400
N_OTHER = {"val": 60, "test": 50, "external": 40}
N_REPLICATES = 11
SEEDS = {"master_seed": MASTER_SEED, "fit_stream": "xpass", "nc2_stream": "xpass-nc2"}


def make_passes(seed: int = 3) -> pd.DataFrame:
    """Synthetic pass table with all four splits, rows of one split not next to each other."""
    rng = np.random.default_rng(seed)
    n = N_TRAIN + sum(N_OTHER.values())
    split = np.concatenate(
        [np.full(N_TRAIN, "train"), *(np.full(size, name) for name, size in N_OTHER.items())]
    )
    split = rng.permutation(split)
    train = split == "train"
    completed = (rng.uniform(size=n) < 0.75).astype(np.int8)
    # A row outside the training split breaks the label check and the fits if it is read.
    completed = np.where(train, completed, 7).astype(np.int8)
    theta = np.where(train, rng.uniform(-np.pi, np.pi, n), np.nan)
    return pd.DataFrame(
        {
            "event_id": [f"event-{i:04d}" for i in range(n)],
            "match_id": np.arange(n) // 25,
            "competition_id": 2,
            "s_x": rng.uniform(0, 105, n),
            "s_y": rng.uniform(0, 68, n),
            "ell": rng.normal(2.5, 0.6, n),
            "theta": theta,
            "completed": completed,
            "split": split,
        }
    )


def make_repo(folder):
    """A git repository with one commit: the manifest records the state of the code."""
    # No hooks, no signing and no identity from the machine: the commit is self-contained.
    options = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    options += ["-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "code.txt").write_text("version 1\n")
    for arguments in (["init", "-q"], ["add", "code.txt"], ["commit", "-q", "-m", "first"]):
        subprocess.run(
            ["git", "-C", str(folder), *options, *arguments], check=True, capture_output=True
        )
    return folder


@pytest.fixture(scope="module")
def frame():
    return make_passes()


@pytest.fixture(scope="module")
def passes_file(tmp_path_factory, frame):
    path = tmp_path_factory.mktemp("xpass_data") / "passes.parquet"
    frame.to_parquet(path, index=False)
    return path


@pytest.fixture(scope="module")
def train(passes_file):
    return load_training_passes(passes_file)


@pytest.fixture(scope="module")
def built(tmp_path_factory, passes_file):
    root = make_repo(tmp_path_factory.mktemp("xpass_built"))
    paths = ClassDataPaths(
        passes=passes_file,
        class_data=root / "data" / "xpass",
        manifest=root / "results" / "xpass" / "class_data.json",
        nc2_group="nc2",
    )
    manifest = build_class_data(paths, repo=root, **SEEDS)
    return paths, manifest, root


# ----- reading -------------------------------------------------------------------------


def test_only_training_rows_are_loaded_in_file_order(frame, train):
    expected = frame.loc[frame["split"] == "train"]
    assert list(train["event_id"]) == list(expected["event_id"])
    assert list(train.columns) == list(CLASS_COLUMNS)
    assert set(train["split"]) == {TRAIN}
    assert list(train.index) == list(range(N_TRAIN))


def test_the_loader_has_no_way_to_ask_for_another_split(passes_file, monkeypatch):
    assert list(inspect.signature(load_training_passes).parameters) == ["path"]
    calls = []
    real = xpass_data.load_passes

    def spy(path, *args, **kwargs):
        calls.append((args, kwargs))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(xpass_data, "load_passes", spy)
    load_training_passes(passes_file)
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args == () and kwargs["splits"] == TRAIN
    assert not kwargs.get("allow_locked", False)


def test_the_module_reads_parquet_only_through_the_guarded_reader():
    source = inspect.getsource(xpass_data)
    assert "read_parquet" not in source
    assert "allow_locked" not in source


@pytest.mark.parametrize("other", ["val", "test", "external"])
def test_rows_of_another_split_are_refused(train, tmp_path, other):
    mixed = train.copy()
    mixed.loc[5, "split"] = other
    for function in (class_tables, completion_prior):
        with pytest.raises(ValueError, match="only"):
            function(mixed)
    tables = class_tables(train)
    tables["completed"] = tables["completed"].copy()
    tables["completed"].loc[0, "split"] = other
    with pytest.raises(ValueError, match="only"):
        write_class_files(tables, tmp_path / "out", stream_name="xpass", repo=tmp_path)
    assert not (tmp_path / "out" / "train_completed.parquet").exists()


def test_a_frame_without_split_column_is_refused(train):
    with pytest.raises(ValueError, match="split"):
        class_tables(train.drop(columns="split"))


# ----- classes and prior ---------------------------------------------------------------


def test_class_split_is_exact(train):
    tables = class_tables(train)
    assert list(tables) == ["completed", "failed"]
    completed, failed = tables["completed"], tables["failed"]
    assert (completed["completed"] == 1).all() and (failed["completed"] == 0).all()
    assert len(completed) + len(failed) == len(train)
    assert set(completed["event_id"]).isdisjoint(failed["event_id"])
    assert set(completed["event_id"]) | set(failed["event_id"]) == set(train["event_id"])
    # The order of the pass table is kept inside each class, with all values of a row.
    for label, table in ((1, completed), (0, failed)):
        expected = train.loc[train["completed"] == label].reset_index(drop=True)
        pd.testing.assert_frame_equal(table, expected)


def test_prior_is_the_training_completion_rate(train):
    prior = completion_prior(train)
    n1 = int((train["completed"] == 1).sum())
    assert prior.n_completed == n1 and prior.n_failed == N_TRAIN - n1
    assert prior.n_passes == N_TRAIN
    assert prior.pi_completed == n1 / N_TRAIN
    assert prior.pi_completed + prior.pi_failed == pytest.approx(1.0, abs=1e-15)


def test_prior_known_answer():
    frame = pd.DataFrame({"completed": [1] * 30 + [0] * 10, "split": "train"})
    prior = completion_prior(frame)
    assert (prior.n_completed, prior.n_failed, prior.pi_completed) == (30, 10, 0.75)
    assert prior.to_dict()["pi_failed"] == 0.25


def test_prior_needs_both_classes():
    with pytest.raises(ValueError, match="both classes"):
        completion_prior(pd.DataFrame({"completed": [1, 1, 1], "split": "train"}))


@pytest.mark.parametrize("bad", [[1, 0, 2], [1.0, 0.5, 0.0], [1, None, 0]])
def test_labels_must_be_zero_or_one(bad):
    with pytest.raises(ValueError, match="completed"):
        labels(pd.DataFrame({"completed": bad}))


# ----- label shuffle -------------------------------------------------------------------


def test_permutation_keeps_the_class_counts(train):
    y = labels(train)
    permuted = permuted_labels(y, MASTER_SEED, "xpass-nc2")
    assert permuted.shape == y.shape
    assert int(permuted.sum()) == int(y.sum())
    assert sorted(permuted.tolist()) == sorted(y.tolist())


def test_permutation_is_reproducible_and_depends_on_seed_and_stream(train):
    y = labels(train)
    first = permuted_labels(y, MASTER_SEED, "xpass-nc2")
    assert np.array_equal(first, permuted_labels(y, MASTER_SEED, "xpass-nc2"))
    assert not np.array_equal(first, permuted_labels(y, MASTER_SEED + 1, "xpass-nc2"))
    assert not np.array_equal(first, permuted_labels(y, MASTER_SEED, "xpass"))


def test_permutation_differs_from_the_recorded_labels(train):
    y = labels(train)
    permuted = permuted_labels(y, MASTER_SEED, "xpass-nc2")
    changed = int((permuted != y).sum())
    # A random permutation changes about 2 pi_1 pi_0 of the labels (0.375 for 0.75).
    rate = 2 * y.mean() * (1 - y.mean())
    assert 0.5 * rate < changed / y.size < 1.5 * rate


def test_shuffled_passes_change_the_label_column_only(train):
    shuffled = shuffled_passes(train, MASTER_SEED, "xpass-nc2")
    others = [column for column in train.columns if column != "completed"]
    pd.testing.assert_frame_equal(shuffled[others], train[others])
    assert np.array_equal(
        labels(shuffled), permuted_labels(labels(train), MASTER_SEED, "xpass-nc2")
    )


def test_shuffle_does_not_change_its_input(train):
    before = train.copy()
    shuffled_passes(train, MASTER_SEED, "xpass-nc2")
    pd.testing.assert_frame_equal(train, before)


def test_shuffled_classes_have_the_sizes_of_the_real_classes(train):
    real = class_tables(train)
    control = class_tables(shuffled_passes(train, MASTER_SEED, "xpass-nc2"))
    for name in CLASS_LABELS:
        assert len(control[name]) == len(real[name])
        assert list(control[name]["event_id"]) != list(real[name]["event_id"])


# ----- replicates of the label shuffle -------------------------------------------------


def _generator(*spawn_key):
    """A generator from the seed sequence written out, without the code of the package."""
    seed = np.random.SeedSequence(entropy=MASTER_SEED, spawn_key=spawn_key)
    return np.random.default_rng(seed)


def test_replicate_0_is_the_single_permutation_of_before(train):
    y = labels(train)
    # The stream of the control without a further key: the spawn key is one number.
    expected = _generator(zlib.crc32(b"xpass-nc2")).permutation(y)
    assert np.array_equal(permuted_labels(y, MASTER_SEED, "xpass-nc2"), expected)
    assert np.array_equal(permuted_labels(y, MASTER_SEED, "xpass-nc2", replicate=0), expected)
    pd.testing.assert_frame_equal(
        shuffled_passes(train, MASTER_SEED, "xpass-nc2", 0),
        shuffled_passes(train, MASTER_SEED, "xpass-nc2"),
    )


def test_replicate_r_has_the_stream_key_r(train):
    y = labels(train)
    for r in (1, 2, 10):
        expected = _generator(zlib.crc32(b"xpass-nc2"), r).permutation(y)
        assert np.array_equal(permuted_labels(y, MASTER_SEED, "xpass-nc2", r), expected)
        assert np.array_equal(labels(shuffled_passes(train, MASTER_SEED, "xpass-nc2", r)), expected)
    with pytest.raises(ValueError, match="replicate"):
        permuted_labels(y, MASTER_SEED, "xpass-nc2", -1)


def test_replicates_differ_from_each_other_and_keep_the_class_counts(train):
    y = labels(train)
    real = class_tables(train)
    every = [permuted_labels(y, MASTER_SEED, "xpass-nc2", r) for r in range(N_REPLICATES)]
    for r, permuted in enumerate(every):
        assert int(permuted.sum()) == int(y.sum()) and permuted.shape == y.shape
        assert not np.array_equal(permuted, y)
        control = class_tables(shuffled_passes(train, MASTER_SEED, "xpass-nc2", r))
        assert {name: len(table) for name, table in control.items()} == {
            name: len(table) for name, table in real.items()
        }
    for a in range(N_REPLICATES):
        for b in range(a + 1, N_REPLICATES):
            assert not np.array_equal(every[a], every[b]), (a, b)


def test_replicates_are_reproducible(train):
    y = labels(train)
    for r in range(N_REPLICATES):
        first = permuted_labels(y, MASTER_SEED, "xpass-nc2", r)
        assert np.array_equal(first, permuted_labels(y.copy(), MASTER_SEED, "xpass-nc2", r))
        assert not np.array_equal(first, permuted_labels(y, MASTER_SEED + 1, "xpass-nc2", r))


def test_replicate_groups():
    assert replicate_group("nc2", 0) == "nc2"
    assert replicate_group("nc2", 3) == "nc2/r3" and replicate_group("nc2", 10) == "nc2/r10"
    assert [group_replicate(replicate_group("nc2", r)) for r in range(12)] == list(range(12))
    for bad in ("nc2/3", "nc2/r0", "nc2/rx", "nc2/r-1", "nc2/r1/x"):
        with pytest.raises(ValueError, match="replicate"):
            group_replicate(bad)


# ----- seeds ---------------------------------------------------------------------------


def test_stream_keys_are_the_crc32_of_the_two_names():
    keys = fit_stream_keys("xpass", "completed")
    assert keys == (zlib.crc32(b"xpass"), zlib.crc32(b"completed"))
    assert all(isinstance(key, int) for key in keys)
    every = {
        fit_stream_keys(stream, name) for stream in ("xpass", "xpass-nc2") for name in CLASS_LABELS
    }
    assert len(every) == 4


def test_stream_keys_of_a_replicate_have_its_number():
    for name in CLASS_LABELS:
        base = fit_stream_keys("xpass-nc2", name)
        # The replicate 0 keeps the two keys of the single permutation of before.
        assert fit_stream_keys("xpass-nc2", name, 0) == base and len(base) == 2
        assert fit_stream_keys("xpass-nc2", name, 7) == (*base, 7)
    every = {
        fit_stream_keys("xpass-nc2", name, r) for name in CLASS_LABELS for r in range(N_REPLICATES)
    }
    assert len(every) == 2 * N_REPLICATES


# ----- files and manifest --------------------------------------------------------------


def test_event_id_hash_depends_on_order_and_content():
    assert event_ids_sha256(["a", "b"]) == event_ids_sha256(pd.Series(["a", "b"]))
    assert event_ids_sha256(["a", "b"]) != event_ids_sha256(["b", "a"])
    assert event_ids_sha256(["ab"]) != event_ids_sha256(["a", "b"])


def test_class_file_names(tmp_path):
    assert class_file(tmp_path, "completed").name == "train_completed.parquet"
    assert class_file(tmp_path / "nc2", "failed") == tmp_path / "nc2" / "train_failed.parquet"
    with pytest.raises(ValueError, match="unknown class"):
        class_file(tmp_path, "val")


def test_build_writes_four_class_files_that_the_fit_reads(built, train):
    paths, manifest, _ = built
    real = class_tables(train)
    for group, entries in (("", manifest["classes"]), ("nc2", manifest["nc2"]["classes"])):
        for name, label in CLASS_LABELS.items():
            path = class_file(paths.folder(group), name)
            entry = entries[name]
            # Plain read of a file made of training rows only (not the pass table).
            table = pd.read_parquet(path)
            assert list(table.columns) == list(CLASS_COLUMNS)
            assert set(table["split"]) == {TRAIN} and set(table["completed"]) == {label}
            assert set(table["event_id"]) <= set(train["event_id"])
            assert entry["n_passes"] == len(table) == len(real[name])
            assert entry["label"] == label
            assert entry["sha256"] == file_sha256(path)
            assert entry["event_ids_sha256"] == event_ids_sha256(table["event_id"])
            # The reader of scripts/03_fit.py accepts the file and sees every row.
            z, theta = load_training_arrays(path)
            assert z.shape == (len(table), 3) and theta.shape == (len(table),)
            assert np.isfinite(z).all() and np.isfinite(theta).all()
            assert np.array_equal(z[:, 2], table["ell"].to_numpy())
    for name in CLASS_LABELS:
        pd.testing.assert_frame_equal(
            pd.read_parquet(class_file(paths.class_data, name)), real[name]
        )


def test_manifest_holds_counts_prior_seed_and_no_pass_data(built, train):
    paths, manifest, _ = built
    prior = completion_prior(train)
    assert manifest["prior"] == prior.to_dict()
    assert manifest["passes"]["n_passes"] == N_TRAIN
    assert manifest["passes"]["split"] == TRAIN
    assert manifest["passes"]["sha256"] == file_sha256(paths.passes)
    assert manifest["passes"]["event_ids_sha256"] == event_ids_sha256(train["event_id"])
    assert manifest["master_seed"] == MASTER_SEED
    assert manifest["fit_stream"] == "xpass" and manifest["nc2"]["stream"] == "xpass-nc2"
    assert manifest["classes"]["completed"]["n_passes"] == prior.n_completed
    assert manifest["classes"]["failed"]["n_passes"] == prior.n_failed
    assert manifest["classes"]["failed"]["stream_keys"] == list(fit_stream_keys("xpass", "failed"))
    nc2 = manifest["nc2"]
    assert nc2["classes"]["completed"]["n_passes"] == prior.n_completed
    assert nc2["classes"]["failed"]["n_passes"] == prior.n_failed
    assert nc2["classes"]["completed"]["stream_keys"] == list(
        fit_stream_keys("xpass-nc2", "completed")
    )
    # The recorded labels inside the permuted classes add up to the real class size.
    recorded = [nc2["classes"][name]["n_recorded_completed"] for name in CLASS_LABELS]
    assert sum(recorded) == prior.n_completed
    assert 0 < nc2["n_labels_changed"] < N_TRAIN
    assert nc2["n_labels_changed"] == 2 * (prior.n_completed - recorded[0])
    text = paths.manifest.read_text()
    assert json.loads(text) == manifest
    assert "event-" not in text


def test_build_is_reproducible(built, tmp_path):
    paths, manifest, _ = built
    again = ClassDataPaths(
        passes=paths.passes,
        class_data=tmp_path / "data",
        manifest=tmp_path / "class_data.json",
        nc2_group="nc2",
    )
    second = build_class_data(again, repo=make_repo(tmp_path / "repo"), **SEEDS)
    for first, other in (
        (manifest["classes"], second["classes"]),
        (manifest["nc2"]["classes"], second["nc2"]["classes"]),
    ):
        for name in CLASS_LABELS:
            assert other[name]["sha256"] == first[name]["sha256"]
            assert other[name]["event_ids_sha256"] == first[name]["event_ids_sha256"]
    assert second["nc2"]["n_labels_changed"] == manifest["nc2"]["n_labels_changed"]


def test_class_data_problems(built, tmp_path):
    paths, _, root = built
    assert class_data_problems(paths, repo=root, **SEEDS) == []
    other_seed = {**SEEDS, "master_seed": MASTER_SEED + 1}
    assert any("seed" in line for line in class_data_problems(paths, repo=root, **other_seed))
    other_stream = {**SEEDS, "nc2_stream": "other"}
    assert any("streams" in line for line in class_data_problems(paths, repo=root, **other_stream))
    absent = ClassDataPaths(paths.passes, tmp_path / "data", tmp_path / "none.json", "nc2")
    assert class_data_problems(absent, repo=root, **SEEDS) == [f"no manifest at {absent.manifest}"]

    # A class file that changed after the manifest was written is seen.
    moved = ClassDataPaths(paths.passes, tmp_path / "copy", paths.manifest, "nc2")
    for group in ("", "nc2"):
        moved.folder(group).mkdir(parents=True)
        for name in CLASS_LABELS:
            source = class_file(paths.folder(group), name)
            class_file(moved.folder(group), name).write_bytes(source.read_bytes())
    assert class_data_problems(moved, repo=root, **SEEDS) == []
    target = class_file(moved.folder("nc2"), "failed")
    pd.read_parquet(target).iloc[:-1].to_parquet(target, index=False)
    assert len(class_data_problems(moved, repo=root, **SEEDS)) == 1
    assert class_data_problems(moved, repo=root, groups=[""], **SEEDS) == []
    class_file(moved.folder(""), "completed").unlink()
    assert any("no class file" in line for line in class_data_problems(moved, repo=root, **SEEDS))


# ----- files of the replicates ---------------------------------------------------------


def _copy_of(built, folder):
    """A copy of the class files and of the manifest of ``built`` in ``folder``."""
    paths, _, _ = built
    copy = ClassDataPaths(paths.passes, folder / "data", folder / "class_data.json", "nc2")
    for group in ("", "nc2"):
        copy.folder(group).mkdir(parents=True)
        for name in CLASS_LABELS:
            source = class_file(paths.folder(group), name)
            class_file(copy.folder(group), name).write_bytes(source.read_bytes())
    copy.manifest.write_text(paths.manifest.read_text())
    return copy


def _stamps(paths, groups):
    return {
        (group, name): (
            class_file(paths.folder(group), name).stat().st_mtime_ns,
            file_sha256(class_file(paths.folder(group), name)),
        )
        for group in groups
        for name in CLASS_LABELS
    }


def test_build_with_replicates_keeps_the_files_of_replicate_0(built, train, tmp_path):
    _, manifest, _ = built
    assert "replicates" not in manifest["nc2"]
    paths = ClassDataPaths(built[0].passes, tmp_path / "data", tmp_path / "manifest.json", "nc2")
    second = build_class_data(paths, repo=make_repo(tmp_path / "repo"), replicates=3, **SEEDS)
    for name in CLASS_LABELS:
        assert second["classes"][name]["sha256"] == manifest["classes"][name]["sha256"]
        assert second["nc2"]["classes"][name] == {
            **manifest["nc2"]["classes"][name],
            "file": second["nc2"]["classes"][name]["file"],
        }
    assert list(second["nc2"]["replicates"]) == ["1", "2"]
    y = labels(train)
    hashes = {second["nc2"]["classes"]["completed"]["event_ids_sha256"]}
    for r in (1, 2):
        entry = second["nc2"]["replicates"][str(r)]
        assert entry["replicate"] == r and entry["stream_keys_of_the_permutation"] == [r]
        permuted = permuted_labels(y, MASTER_SEED, "xpass-nc2", r)
        assert entry["n_labels_changed"] == int((permuted != y).sum())
        group = f"nc2/r{r}"
        assert manifest_entries(second, group) == entry["classes"]
        for name, label in CLASS_LABELS.items():
            path = class_file(paths.folder(group), name)
            assert path == tmp_path / "data" / "nc2" / f"r{r}" / f"train_{name}.parquet"
            table = pd.read_parquet(path)
            pd.testing.assert_frame_equal(
                table.drop(columns="completed"),
                train.loc[permuted == label].reset_index(drop=True).drop(columns="completed"),
            )
            assert set(table["completed"]) == {label}
            item = entry["classes"][name]
            assert item["sha256"] == file_sha256(path)
            assert item["n_passes"] == manifest["classes"][name]["n_passes"]
            assert item["stream_keys"] == list(fit_stream_keys("xpass-nc2", name, r))
            z, theta = load_training_arrays(path)
            assert z.shape == (len(table), 3) and np.isfinite(theta).all()
        hashes.add(entry["classes"]["completed"]["event_ids_sha256"])
    # Three permutations, three different completed classes.
    assert len(hashes) == 3
    assert "event-" not in paths.manifest.read_text()
    assert class_data_problems(paths, repo=tmp_path, replicates=3, **SEEDS) == []


def test_replicates_are_added_without_a_change_of_the_files_that_exist(built, tmp_path):
    _, manifest, root = built
    paths = _copy_of(built, tmp_path)
    before = _stamps(paths, ["", "nc2"])
    lacking = class_data_problems(paths, repo=root, replicates=3, **SEEDS)
    assert len(lacking) == 2 and all("no class files of the group" in line for line in lacking)
    assert class_data_problems(paths, repo=root, **SEEDS) == []

    assert add_replicates(paths, repo=root, replicates=3, **SEEDS) == [1, 2]
    assert _stamps(paths, ["", "nc2"]) == before
    after = json.loads(paths.manifest.read_text())
    for key in ("passes", "prior", "classes", "master_seed", "git_commit"):
        assert after[key] == manifest[key]
    assert {key: after["nc2"][key] for key in manifest["nc2"]} == manifest["nc2"]
    assert class_data_problems(paths, repo=root, replicates=3, **SEEDS) == []

    # The added files are those of a build of everything in one go.
    whole = ClassDataPaths(paths.passes, tmp_path / "whole", tmp_path / "whole.json", "nc2")
    full = build_class_data(whole, repo=root, replicates=3, **SEEDS)
    for r in ("1", "2"):
        for name in CLASS_LABELS:
            added = after["nc2"]["replicates"][r]["classes"][name]
            assert added["sha256"] == full["nc2"]["replicates"][r]["classes"][name]["sha256"]

    # Nothing to do the second time; a lost file is written again, and only this one.
    assert add_replicates(paths, repo=root, replicates=3, **SEEDS) == []
    kept = _stamps(paths, ["", "nc2", "nc2/r1"])
    lost = class_file(paths.folder("nc2/r2"), "failed")
    wanted = file_sha256(lost)
    lost.unlink()
    assert any(
        "no class file" in line
        for line in class_data_problems(paths, repo=root, replicates=3, **SEEDS)
    )
    assert add_replicates(paths, repo=root, replicates=3, **SEEDS) == [2]
    assert file_sha256(lost) == wanted and _stamps(paths, ["", "nc2", "nc2/r1"]) == kept
    assert add_replicates(paths, repo=root, replicates=4, **SEEDS) == [3]
    assert list(json.loads(paths.manifest.read_text())["nc2"]["replicates"]) == ["1", "2", "3"]


def test_replicates_are_not_added_to_class_files_that_are_not_current(built, tmp_path):
    _, _, root = built
    paths = _copy_of(built, tmp_path)
    target = class_file(paths.folder("nc2"), "failed")
    pd.read_parquet(target).iloc[:-1].to_parquet(target, index=False)
    with pytest.raises(ValueError, match="not current"):
        add_replicates(paths, repo=root, replicates=3, **SEEDS)
    assert not paths.folder("nc2/r1").exists()
