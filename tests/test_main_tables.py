"""Main experiment: tables, checks, the H1 rule and the files of one run.

The inputs are small synthetic result files (``main_helpers``) whose means are known:
the direction score of a model differs from IND of the same budget by the offset of its
family, and nothing else differs.
"""

import importlib.util
import json
import shutil
import subprocess
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cylmix import main_report
from cylmix.config import load_config
from cylmix.main_report import MainPaths, build, h1_record, h1_stem, h1_text, load_split, write
from cylmix.main_tables import (
    ABOVE,
    BELOW,
    CONTAINS,
    DOES_NOT_HELP,
    HELPS,
    MIXED,
    budget_table,
    check_identities,
    check_table_identities,
    final_run_ranges,
    fits_table,
    h1_outcome,
    h1_verdict,
    interval_position,
)
from cylmix.provenance import file_sha256
from cylmix.stats import paired_bootstrap
from cylmix.tables import read_score_set, score_set
from main_helpers import (
    COMPETITIONS,
    CORE,
    EXTERNAL,
    MASTER_SEED,
    OFFSETS,
    controls,
    final_runs,
    p_feasible,
    write_results,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "main_experiment.yaml"
N_RESAMPLES = 200
LEVEL = 0.95
BOOTSTRAP = {"master_seed": MASTER_SEED, "n_resamples": N_RESAMPLES, "level": LEVEL}
# Matches per competition and passes per match of each synthetic split.
SPLITS = {"val": (3, 5), "test": (3, 6), "external": (4, 4)}
VAL_FILES = [
    "table1_budgets.csv",
    "table1_budgets.tex",
    "tableS1_budgets_raw.csv",
    "tableS1_budgets_raw.tex",
    "table2_equal_k.csv",
    "table2_equal_k.tex",
    "table4_leak.csv",
    "table4_leak.tex",
    "table5_fits.csv",
    "table5_fits.tex",
    "tableS2_competitions.csv",
    *(f"tableS2_competitions_competition{c}.tex" for c in CORE),
    "paired_differences.csv",
    "metadata.json",
]
EXTERNAL_FILES = ["table3_external.csv", *(f"table3_external_competition{c}.tex" for c in EXTERNAL)]
FIGURE_FILES = [
    f"{stem}.{suffix}"
    for stem in ("figure1_forecast_vs_parameters", "figure2_difference_by_budget")
    for suffix in ("pdf", "png", "csv")
]


def _git(repo, *arguments):
    options = ["-c", "user.name=tester", "-c", "user.email=tester@example.com"]
    done = subprocess.run(
        ["git", "-C", str(repo), *options, *arguments], check=True, capture_output=True, text=True
    )
    return done.stdout.strip()


def _paths(root):
    return MainPaths.under(root, load_config(CONFIG))


def _config_files():
    return {
        "main": CONFIG,
        "budgets": ROOT / "configs" / "budgets.yaml",
        "experiment": ROOT / "configs" / "experiment.yaml",
    }


def _write(result, root, repo):
    return write(
        result,
        controls(),
        _paths(root),
        **BOOTSTRAP,
        config_files=_config_files(),
        report_block=load_config(CONFIG)["report"],
        repo=repo,
    )


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    """Result files of all models on three splits, and a clean git repository."""
    root = tmp_path_factory.mktemp("main")
    tables = write_results(root, SPLITS)
    repo = tmp_path_factory.mktemp("repo")
    (repo / "code.txt").write_text("code\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "code.txt")
    _git(repo, "commit", "-q", "-m", "first")
    return {"root": root, "tables": tables, "repo": repo}


@pytest.fixture(scope="module")
def val(results):
    return build(controls(), _paths(results["root"]), "val", COMPETITIONS, **BOOTSTRAP)


@pytest.fixture(scope="module")
def final(results):
    return build(controls(), _paths(results["root"]), "test", COMPETITIONS, **BOOTSTRAP)


@pytest.fixture
def copy(results, tmp_path):
    """A private copy of the result files, for a test that damages one of them."""
    root = tmp_path / "copy"
    shutil.copytree(results["root"], root)
    return root


def _rewrite(root, name, split, change):
    """Apply ``change`` to the per-pass table of one model and write it back."""
    file = root / "data" / "scores" / f"{name}__{split}.parquet"
    frame = change(pd.read_parquet(file))
    frame.to_parquet(file, index=False)


def _edit_json(file, change):
    content = json.loads(file.read_text())
    change(content)
    file.write_text(json.dumps(content))


# ----- controls ------------------------------------------------------------------------


def test_controls_hold_the_24_models_and_the_budgets():
    c = controls()
    assert len(c.models) == 24 and len(set(c.model_names)) == 24
    assert c.model_names[:8] == [f"IND-{K}" for K in (4, 6, 8, 12, 16, 24, 32, 48)]
    assert [budget.name for budget in c.budgets] == ["B1", "B2", "B3", "B4"]
    assert [budget.q for budget in c.budgets] == [71, 143, 287, 575]
    for budget in c.budgets:
        assert list(budget.models) == ["IND", "CYL", "HIERF", "HIERI", "GMM4"]
        for family in ("IND", "CYL", "HIERF", "HIERI"):
            assert budget.models[family].q == budget.q
    assert [budget.models["GMM4"].q for budget in c.budgets] == [74, 149, 284, 569]
    assert [budget.models["IND"].name for budget in c.budgets] == [
        "IND-6",
        "IND-12",
        "IND-24",
        "IND-48",
    ]
    pairs = [(model.name, reference.name) for model, reference in c.equal_k]
    assert pairs == [
        ("CYL-4", "IND-4"),
        ("CYL-8", "IND-8"),
        ("CYL-16", "IND-16"),
        ("CYL-32", "IND-32"),
    ]
    assert c.h1_metric == "F_B" and c.verdict_split == "test"


def test_seed_keys_depend_on_the_split_and_the_competition_only():
    c = controls()
    assert c.seed_keys_of("val") == (51,)
    assert c.seed_keys_of("test") == (52,)
    assert c.seed_keys_of("external", 9) == (53, 9)
    assert c.seed_keys_of("val", 11) == (51, 11)
    with pytest.raises(ValueError, match="no bootstrap seed key"):
        c.seed_keys_of("train")


def test_the_code_of_the_tables_never_reads_the_passes():
    for module in ("main_tables", "main_report", "main_figures"):
        source = (ROOT / "src" / "cylmix" / f"{module}.py").read_text()
        assert "cylmix.data" not in source and "load_passes" not in source
        assert "passes.parquet" not in source


# ----- Table 1 and its relatives -------------------------------------------------------


def test_table1_means_equal_a_hand_computation(results, val):
    table = val.tables["table1_budgets"]
    frames = results["tables"]["val"]
    assert list(table["budget"]) == [b for b in ("B1", "B2", "B3", "B4") for _ in range(5)]
    assert list(table["model"][:5]) == ["IND-6", "CYL-4", "HIERF-4", "HIERI-4", "GMM4-5"]
    assert (table["n"] == 60).all() and (table["n_feasible"] == 60).all()
    assert (table["n_matches"] == 12).all()
    assert list(table["q"][:5]) == [71, 71, 71, 71, 74]
    exact = table[table["family"] != "GMM4"]
    assert (exact["q"] == exact["q_budget"]).all()
    rows = table.set_index("model")
    for name in ("IND-6", "CYL-4", "HIERI-16", "IND-48"):
        for metric in ("J_B", "A_B", "D_B", "L_B", "F_B"):
            by_hand = sum(frames[name][metric]) / 60
            assert rows.loc[name, metric] == pytest.approx(by_hand, abs=1e-12)
    assert rows.loc["GMM4-5", "F_B"] == pytest.approx(sum(frames["GMM4-5"]["F_B"]) / 60)


def test_table1_differences_are_the_known_offsets(val):
    rows = val.tables["table1_budgets"].set_index("model")
    for budget, K in (("B1", 4), ("B2", 8), ("B3", 16), ("B4", 32)):
        for family in ("CYL", "HIERF", "HIERI"):
            row = rows.loc[f"{family}-{K}"]
            assert row["budget"] == budget and row["reference"].startswith("IND-")
            # Only the direction score differs, so D_B, F_B and J_B move by the offset.
            for metric in ("D_B", "F_B", "J_B"):
                # log G differs between models, so the conditioned parts carry its noise.
                assert abs(row[f"{metric}_minus_IND"] - OFFSETS[family]) < 0.06
                assert row[f"{metric}_minus_IND_lower"] <= row[f"{metric}_minus_IND"]
                assert row[f"{metric}_minus_IND"] <= row[f"{metric}_minus_IND_upper"]
            assert row["L_B_minus_IND"] == pytest.approx(0.0, abs=1e-12)


def test_raw_supplement_differences_are_exactly_the_offsets(val):
    table = val.tables["tableS1_budgets_raw"]
    assert [c for c in table.columns if c in ("J", "A", "D", "L", "F")] == ["J", "A", "D", "L", "F"]
    rows = table.set_index("model")
    for family in ("CYL", "HIERF", "HIERI"):
        row = rows.loc[f"{family}-8"]
        for metric in ("D", "F", "J"):
            assert row[f"{metric}_minus_IND"] == pytest.approx(OFFSETS[family], abs=1e-12)
        for metric in ("A", "L"):
            assert row[f"{metric}_minus_IND"] == pytest.approx(0.0, abs=1e-12)
            assert row[f"{metric}_minus_IND_lower"] == pytest.approx(0.0, abs=1e-12)
    gmm4 = rows.loc["GMM4-10"]
    assert gmm4["F_minus_IND"] == pytest.approx(OFFSETS["GMM4"], abs=1e-12)
    assert gmm4["J_minus_IND"] == pytest.approx(OFFSETS["GMM4"], abs=1e-12)


def test_reference_rows_and_gmm4_rows_have_empty_cells(val):
    for stem, parts in (("table1_budgets", ("D_B", "L_B")), ("tableS1_budgets_raw", ("D", "L"))):
        table = val.tables[stem]
        gmm4 = table[table["family"] == "GMM4"]
        assert len(gmm4) == 4
        for metric in parts:
            assert gmm4[metric].isna().all()
            for suffix in ("", "_lower", "_upper"):
                assert gmm4[f"{metric}_minus_IND{suffix}"].isna().all()
        other = [m for m in table.columns if m in ("J_B", "A_B", "F_B", "J", "A", "F")]
        assert len(other) == 3 and gmm4[other].notna().all().all()
        reference = table[table["family"] == "IND"]
        differences = [c for c in table.columns if "_minus_IND" in c]
        assert len(differences) == 15 and reference[differences].isna().all().all()
        rest = table[~table["family"].isin(["IND", "GMM4"])]
        assert rest[differences].notna().all().all()


def test_interval_equals_a_direct_call_of_the_paired_bootstrap(results, val):
    frames = results["tables"]["val"]
    ids = frames["IND-12"]
    rows = val.tables["table1_budgets"].set_index("model")
    for name, metric in (("CYL-8", "F_B"), ("HIERF-8", "J_B"), ("GMM4-10", "A_B")):
        direct = paired_bootstrap(
            frames[name][metric].to_numpy(),
            frames["IND-12"][metric].to_numpy(),
            ids["match_id"].to_numpy(),
            ids["competition_id"].to_numpy(),
            master_seed=MASTER_SEED,
            seed_keys=(51,),
            n_resamples=N_RESAMPLES,
            level=LEVEL,
        )
        row = rows.loc[name]
        assert row[f"{metric}_minus_IND"] == direct.mean_difference
        assert row[f"{metric}_minus_IND_lower"] == direct.lower
        assert row[f"{metric}_minus_IND_upper"] == direct.upper
        assert direct.lower < direct.upper
    # The seed stream is the named stream of the master seed with the key of the split.
    assert direct.seed_entropy == MASTER_SEED
    assert direct.seed_spawn_key == tuple(val.pass_sets["val"]["seed_spawn_key"])
    assert val.pass_sets["val"]["seed_keys"] == [51]


def test_other_seed_keys_give_another_interval(results, val):
    frames = results["tables"]["val"]
    ids = frames["IND-12"]
    other = paired_bootstrap(
        frames["CYL-8"]["F_B"].to_numpy(),
        frames["IND-12"]["F_B"].to_numpy(),
        ids["match_id"].to_numpy(),
        ids["competition_id"].to_numpy(),
        master_seed=MASTER_SEED,
        seed_keys=(52,),
        n_resamples=N_RESAMPLES,
    )
    row = val.tables["table1_budgets"].set_index("model").loc["CYL-8"]
    assert (row["F_B_minus_IND_lower"], row["F_B_minus_IND_upper"]) != (other.lower, other.upper)


def test_equal_k_table(results, val):
    table = val.tables["table2_equal_k"]
    frames = results["tables"]["val"]
    assert list(table["K"]) == [4, 8, 16, 32]
    assert list(table["model"]) == ["CYL-4", "CYL-8", "CYL-16", "CYL-32"]
    assert list(table["reference"]) == ["IND-4", "IND-8", "IND-16", "IND-32"]
    assert list(table["q"]) == [71, 143, 287, 575] and list(table["q_reference"]) == [
        47,
        95,
        191,
        383,
    ]
    row = table.set_index("K").loc[16]
    assert row["F_B"] == pytest.approx(frames["CYL-16"]["F_B"].mean())
    assert row["F_B_reference"] == pytest.approx(frames["IND-16"]["F_B"].mean())
    ids = frames["IND-16"]
    direct = paired_bootstrap(
        frames["CYL-16"]["D_B"].to_numpy(),
        frames["IND-16"]["D_B"].to_numpy(),
        ids["match_id"].to_numpy(),
        ids["competition_id"].to_numpy(),
        master_seed=MASTER_SEED,
        seed_keys=(51,),
        n_resamples=N_RESAMPLES,
    )
    found = (row["D_B_minus_IND"], row["D_B_minus_IND_lower"], row["D_B_minus_IND_upper"])
    assert found == (direct.mean_difference, direct.lower, direct.upper)


def test_competition_tables_use_the_passes_and_the_key_of_the_competition(results, val):
    table = val.tables["tableS2_competitions"]
    frames = results["tables"]["val"]
    assert list(dict.fromkeys(table["competition_id"])) == list(CORE)
    assert list(dict.fromkeys(table["competition"])) == list(CORE.values())
    assert len(table) == 4 * 20
    assert (table["n"] == 15).all() and (table["n_matches"] == 3).all()
    used = (frames["IND-24"]["competition_id"] == 11).to_numpy()
    row = table[(table["competition_id"] == 11) & (table["model"] == "CYL-16")].iloc[0]
    assert row["F_B"] == pytest.approx(frames["CYL-16"]["F_B"].to_numpy()[used].mean())
    direct = paired_bootstrap(
        frames["CYL-16"]["F_B"].to_numpy()[used],
        frames["IND-24"]["F_B"].to_numpy()[used],
        frames["IND-24"]["match_id"].to_numpy()[used],
        frames["IND-24"]["competition_id"].to_numpy()[used],
        master_seed=MASTER_SEED,
        seed_keys=(51, 11),
        n_resamples=N_RESAMPLES,
    )
    found = (row["F_B_minus_IND"], row["F_B_minus_IND_lower"], row["F_B_minus_IND_upper"])
    assert found == (direct.mean_difference, direct.lower, direct.upper)
    assert val.pass_sets["val/competition 11"]["seed_keys"] == [51, 11]
    assert val.pass_sets["val/competition 11"]["n"] == 15


def test_external_table_is_built_with_the_test_split_only(results, val, final):
    assert "table3_external" not in val.tables
    table = final.tables["table3_external"]
    frames = results["tables"]["external"]
    assert list(dict.fromkeys(table["competition_id"])) == [9, 43]
    assert len(table) == 2 * 20 and (table["n"] == 16).all() and (table["n_matches"] == 4).all()
    metrics = [c for c in table.columns if c in ("J_B", "A_B", "D_B", "L_B", "F_B")]
    assert metrics == ["F_B", "J_B"]
    assert sum("_minus_IND" in c for c in table.columns) == 6
    used = (frames["IND-6"]["competition_id"] == 43).to_numpy()
    row = table[(table["competition_id"] == 43) & (table["model"] == "CYL-4")].iloc[0]
    direct = paired_bootstrap(
        frames["CYL-4"]["F_B"].to_numpy()[used],
        frames["IND-6"]["F_B"].to_numpy()[used],
        frames["IND-6"]["match_id"].to_numpy()[used],
        frames["IND-6"]["competition_id"].to_numpy()[used],
        master_seed=MASTER_SEED,
        seed_keys=(53, 43),
        n_resamples=N_RESAMPLES,
    )
    found = (row["F_B_minus_IND"], row["F_B_minus_IND_lower"], row["F_B_minus_IND_upper"])
    assert found == (direct.mean_difference, direct.lower, direct.upper)
    assert final.pass_sets["test"]["seed_keys"] == [52]
    assert final.pass_sets["external/competition 43"]["seed_keys"] == [53, 43]
    assert (final.tables["table1_budgets"]["n"] == 72).all()


def test_paired_long_table_holds_every_difference_of_the_tables(val, final):
    paired = val.paired
    assert set(paired["passes"]) == {"val", *(f"val/competition {c}" for c in CORE)}
    assert set(paired["comparison"]) == {"budget", "equal K"}
    # Budget tables: 4 budgets x (3 families x 5 scores + GMM4 x 3 scores), twice (raw).
    pooled = paired[(paired["passes"] == "val") & (paired["comparison"] == "budget")]
    assert len(pooled) == 2 * 4 * 18
    assert len(paired[paired["comparison"] == "equal K"]) == 4 * 5
    row = pooled[(pooled["model"] == "CYL-32") & (pooled["metric"] == "F_B")].iloc[0]
    table_row = val.tables["table1_budgets"].set_index("model").loc["CYL-32"]
    assert row["mean_difference"] == table_row["F_B_minus_IND"]
    assert row["n_rows"] == 60 and row["n_matches"] == 12 and row["reference"] == "IND-48"
    assert {"external/competition 9", "external/competition 43"} <= set(final.paired["passes"])


def test_infeasible_passes_are_left_out_of_the_conditioned_scores(tmp_path):
    tables = write_results(tmp_path, {"val": (3, 5)}, n_infeasible=2)["val"]
    result = build(controls(), _paths(tmp_path), "val", COMPETITIONS, **BOOTSTRAP)
    table = result.tables["table1_budgets"]
    assert (table["n"] == 60).all() and (table["n_feasible"] == 58).all()
    feasible = tables["CYL-8"]["feasible"].to_numpy()
    assert (~feasible).sum() == 2
    row = table.set_index("model").loc["CYL-8"]
    assert row["F_B"] == pytest.approx(tables["CYL-8"]["F_B"].to_numpy()[feasible].mean())
    raw = result.tables["tableS1_budgets_raw"].set_index("model").loc["CYL-8"]
    assert raw["F"] == pytest.approx(tables["CYL-8"]["F"].mean())
    assert result.checks["n_infeasible_passes"]["val"] == 2
    paired = result.paired[(result.paired["passes"] == "val") & (result.paired["metric"] == "F_B")]
    assert (paired["n_rows"] == 58).all()


# ----- checks that must fail loudly ----------------------------------------------------


def test_identities_hold_and_the_largest_deviation_is_recorded(val, final):
    assert val.identities["tolerance"] == 1e-9
    per_pass = val.identities["per_pass"]["val"]
    assert set(per_pass) == {
        "J = A + D + L",
        "F = D + L",
        "J = A + F",
        "J_B = A_B + D_B + L_B",
        "F_B = D_B + L_B",
        "J_B = A_B + F_B",
    }
    # GMM4 has no D and L: it is checked on the identities with F only.
    assert per_pass["J = A + D + L"]["n_models"] == 20
    assert per_pass["J_B = A_B + F_B"]["n_models"] == 24
    assert 0.0 <= val.identities["largest_deviation"] < 1e-12
    assert set(val.identities["table_rows"]) == {
        "table1_budgets",
        "tableS1_budgets_raw",
        "table2_equal_k",
        "tableS2_competitions",
    }
    assert set(final.identities["per_pass"]) == {"test", "external"}


@pytest.mark.parametrize(
    ("name", "column", "label"),
    [
        ("CYL-8", "J_B", "J_B = A_B \\+ D_B \\+ L_B"),
        ("HIERF-16", "F_B", "F_B = D_B \\+ L_B"),
        ("IND-4", "J", "J = A \\+ D \\+ L"),
        ("GMM4-19", "J", "J = A \\+ F"),
    ],
)
def test_identity_check_fires_on_a_corrupted_file(copy, name, column, label):
    def change(frame):
        frame.loc[7, column] += 1e-6
        return frame

    _rewrite(copy, name, "val", change)
    with pytest.raises(ValueError, match=f"identity {label} fails for {name}.*val-"):
        build(controls(), _paths(copy), "val", COMPETITIONS, **BOOTSTRAP)


def test_identity_check_fires_on_a_value_that_is_not_a_number(results):
    frames = {name: results["tables"]["val"][name].copy() for name in ("IND-6", "CYL-4")}
    check_identities(score_set(frames), 1e-9)
    frames["CYL-4"].loc[3, "D_B"] = np.nan
    with pytest.raises(ValueError, match="identity J_B = A_B \\+ D_B \\+ L_B fails for CYL-4"):
        check_identities(score_set(frames), 1e-9)
    # A deviation below the tolerance passes and is reported.
    frames["CYL-4"] = results["tables"]["val"]["CYL-4"].copy()
    frames["CYL-4"].loc[3, "J"] += 4e-10
    found = check_identities(score_set(frames), 1e-9)["J = A + D + L"]
    assert found["model"] == "CYL-4" and found["largest_deviation"] == pytest.approx(
        4e-10, rel=1e-3
    )


def test_table_row_identity_check_fires(val):
    table = val.tables["table1_budgets"].copy()
    assert check_table_identities(table, 1e-9, "t") < 1e-12
    table.loc[1, "F_B"] += 1e-6
    with pytest.raises(ValueError, match="F_B = D_B \\+ L_B fails in the table t, row of CYL-4"):
        check_table_identities(table, 1e-9, "t")


def test_event_order_check_fires(copy):
    def swap(frame):
        order = list(range(len(frame)))
        order[0], order[1] = order[1], order[0]
        return frame.iloc[order].reset_index(drop=True)

    _rewrite(copy, "HIERI-8", "val", swap)
    with pytest.raises(ValueError, match="event_id.*HIERI-8.*not scored on the same passes"):
        build(controls(), _paths(copy), "val", COMPETITIONS, **BOOTSTRAP)


def test_a_table_with_other_passes_is_an_error(copy):
    _rewrite(copy, "CYL-4", "val", lambda frame: frame.iloc[:-1])
    with pytest.raises(ValueError, match="CYL-4 has 59 passes.*not scored on the same passes"):
        build(controls(), _paths(copy), "val", COMPETITIONS, **BOOTSTRAP)


def test_a_different_feasible_mask_is_an_error(copy):
    def flip(frame):
        frame.loc[5, "feasible"] = False
        return frame

    _rewrite(copy, "GMM4-38", "val", flip)
    with pytest.raises(ValueError, match="'feasible' of GMM4-38.*not scored on the same passes"):
        build(controls(), _paths(copy), "val", COMPETITIONS, **BOOTSTRAP)


def test_minus_infinity_on_a_feasible_pass_is_an_error(copy):
    def change(frame):
        for column in ("J_B", "D_B", "F_B"):
            frame.loc[2, column] = -np.inf
        return frame

    _rewrite(copy, "CYL-16", "val", change)
    with pytest.raises(ValueError, match="CYL-16"):
        build(controls(), _paths(copy), "val", COMPETITIONS, **BOOTSTRAP)


def test_missing_files_and_failed_fits_are_errors(copy):
    paths = _paths(copy)
    paths.scores_file("HIERF-32", "val").unlink()
    with pytest.raises(FileNotFoundError, match="1 per-pass score files.*HIERF-32__val.parquet"):
        build(controls(), paths, "val", COMPETITIONS, **BOOTSTRAP)
    _edit_json(paths.fit_report_file("IND-48"), lambda r: r.update(status="numerical-failure"))
    with pytest.raises(ValueError, match="IND-48.*numerical failure.*no budget is dropped"):
        build(controls(), paths, "val", COMPETITIONS, **BOOTSTRAP)


def test_inputs_that_do_not_belong_together_are_errors(copy):
    paths = _paths(copy)
    with pytest.raises(ValueError, match="external split is built together"):
        build(controls(), paths, "external", COMPETITIONS, **BOOTSTRAP)
    swapped = {"core": {**CORE, 99: "Other"}, "external": EXTERNAL}
    with pytest.raises(ValueError, match="hold the competitions.*expected"):
        build(controls(), paths, "val", swapped, **BOOTSTRAP)
    _edit_json(paths.summary_file("CYL-8", "val"), lambda s: s.update(split="test"))
    with pytest.raises(ValueError, match="CYL-8 on val has split = 'test'"):
        build(controls(), paths, "val", COMPETITIONS, **BOOTSTRAP)
    _edit_json(paths.summary_file("CYL-8", "val"), lambda s: s.update(split="val"))
    paths.model_file("CYL-8").write_text("another model")
    with pytest.raises(ValueError, match="model file of CYL-8 is not the one of its fit report"):
        build(controls(), paths, "val", COMPETITIONS, **BOOTSTRAP)


def test_summary_of_another_model_file_is_an_error(copy):
    paths = _paths(copy)
    _edit_json(paths.summary_file("IND-6", "val"), lambda s: s.update(model_sha256="0" * 64))
    with pytest.raises(ValueError, match="summary of IND-6 on val has model_sha256"):
        build(controls(), paths, "val", COMPETITIONS, **BOOTSTRAP)


# ----- leak and fit tables -------------------------------------------------------------


def test_leak_table(results, val):
    table = val.tables["table4_leak"]
    assert list(table["model"]) == controls().model_names
    row = table.set_index("model").loc["HIERI-32"]
    spec = next(s for s in controls().models if s.name == "HIERI-32")
    p = p_feasible(spec)
    assert row["leak_total"] == pytest.approx(1 - p)
    assert row["leak_total_se"] == pytest.approx(np.sqrt(p * (1 - p) / 5e6))
    log_g = results["tables"]["val"]["HIERI-32"]["log_G"].to_numpy()
    assert row["leak_given_start"] == pytest.approx(np.mean(1 - np.exp(log_g)), abs=1e-14)
    assert row["leak_given_start"] == pytest.approx(row["leak_given_start_summary"], abs=1e-12)
    assert row["n"] == 60 and row["n_infeasible"] == 0 and bool(row["quadrature_ok"])


def test_leak_that_differs_from_the_summary_is_an_error(copy):
    def change(summary):
        summary["leak"]["leak_given_start"] += 1e-6

    _edit_json(_paths(copy).summary_file("CYL-32", "val"), change)
    with pytest.raises(ValueError, match="mean of 1 - G\\(s\\) of CYL-32"):
        build(controls(), _paths(copy), "val", COMPETITIONS, **BOOTSTRAP)


def test_fit_table_reads_3_and_10_final_runs(val):
    table = val.tables["table5_fits"].set_index("model")
    assert len(table) == 24
    assert table.loc["IND-8", "n_final_runs"] == 10 and table.loc["HIERF-4", "n_final_runs"] == 10
    assert table.loc["CYL-8", "n_final_runs"] == 3 and table.loc["GMM4-5", "n_final_runs"] == 3
    # 10 runs: best, best - 0.01, ..., best - 0.09. 3 runs: best, best - 0.005, best - 0.02.
    assert table.loc["IND-8", "final_range_all"] == pytest.approx(0.09)
    assert table.loc["IND-8", "final_range_best3"] == pytest.approx(0.02)
    assert table.loc["CYL-8", "final_range_all"] == pytest.approx(0.02)
    assert table.loc["CYL-8", "final_range_best3"] == pytest.approx(0.02)
    spec = next(s for s in controls().models if s.name == "IND-8")
    assert table.loc["IND-8", "train_log_likelihood"] == max(final_runs(spec))
    assert table.loc["IND-8", "status"] == "converged" and not table.loc["IND-8", "flagged"]
    assert table.loc["IND-8", "iterations"] == 108 and table.loc["IND-8", "wall_seconds"] == 18.0
    assert table.loc["CYL-32", "safeguards_final"] == "kappa_max"
    assert table.loc["CYL-8", "safeguards_final"] == ""
    ten = [name for name in controls().model_names if name.startswith(("IND-", "HIERF-"))]
    assert val.checks["n_final_runs"] == {
        "3": [name for name in controls().model_names if name not in ten],
        "10": ten,
    }


def test_final_run_ranges():
    assert final_run_ranges([-3.0, -1.0, -2.0, -1.5]) == (4, 2.0, 1.0)
    assert final_run_ranges([-1.0, None, -1.25]) == (2, 0.25, 0.25)
    assert final_run_ranges([-1.0]) == (1, 0.0, 0.0)
    count, all_runs, best = final_run_ranges([None, float("nan")])
    assert count == 0 and np.isnan(all_runs) and np.isnan(best)


def test_fit_table_counts_failed_runs_and_checks_the_recorded_range(results):
    paths = _paths(results["root"])
    reports = {
        name: json.loads(paths.fit_report_file(name).read_text()) for name in controls().model_names
    }
    reports["CYL-4"]["final_log_likelihoods"][0] = None
    reports["CYL-4"]["final_log_likelihood_range"] = 0.005
    row = fits_table(reports, controls()).set_index("model").loc["CYL-4"]
    assert row["n_final_runs"] == 3 and row["n_final_runs_failed"] == 1
    assert row["final_range_all"] == pytest.approx(0.005)
    reports["CYL-4"]["final_log_likelihood_range"] = 0.5
    with pytest.raises(ValueError, match="fit report of CYL-4 gives the range"):
        fits_table(reports, controls())


# ----- H1 ------------------------------------------------------------------------------

UP, AROUND, DOWN = (0.01, 0.03), (-0.01, 0.02), (-0.03, -0.01)


@pytest.mark.parametrize(
    ("intervals", "expected"),
    [
        ([UP, UP, UP, UP], HELPS),
        ([UP, AROUND, UP, UP], HELPS),
        ([DOWN, UP, UP, UP], HELPS),
        ([UP, UP, AROUND, AROUND], MIXED),
        ([UP, DOWN, UP, DOWN], MIXED),
        ([AROUND, UP, DOWN, UP], MIXED),
        ([UP, AROUND, AROUND, AROUND], DOES_NOT_HELP),
        ([UP, DOWN, DOWN, AROUND], DOES_NOT_HELP),
        ([AROUND, AROUND, AROUND, AROUND], DOES_NOT_HELP),
        ([DOWN, DOWN, DOWN, DOWN], DOES_NOT_HELP),
        # An interval that touches 0 contains 0: it does not count as above.
        ([(0.0, 0.02), UP, UP, AROUND], MIXED),
        ([(0.0, 0.02), UP, UP, UP], HELPS),
        ([(0.0, 0.02), (0.0, 0.01), UP, UP], MIXED),
        ([(0.0, 0.02), (0.0, 0.01), (0.0, 0.5), UP], DOES_NOT_HELP),
        ([(1e-300, 0.02), UP, UP, AROUND], HELPS),
    ],
)
def test_h1_rule(intervals, expected):
    assert h1_verdict(intervals) == expected


def test_interval_positions_and_bad_input():
    assert interval_position(0.1, 0.2) == ABOVE
    assert interval_position(-0.2, -0.1) == BELOW
    assert interval_position(-0.1, 0.1) == CONTAINS
    assert interval_position(0.0, 0.1) == CONTAINS
    assert interval_position(-0.1, 0.0) == CONTAINS
    assert interval_position(0.0, 0.0) == CONTAINS
    for lower, upper in ((0.2, 0.1), (float("nan"), 0.1), (0.0, float("inf"))):
        with pytest.raises(ValueError, match="not an interval"):
            interval_position(lower, upper)
    with pytest.raises(ValueError, match="4 budgets"):
        h1_verdict([UP, UP, UP])
    with pytest.raises(ValueError, match="4 budgets"):
        h1_verdict([UP] * 5)


def _paired_rows(intervals):
    c = controls()
    rows = []
    for budget, (lower, upper) in zip(c.budgets, intervals, strict=True):
        for family, shift in (("CYL", 0.0), ("HIERF", 5.0)):
            rows.append(
                {
                    "budget": budget.name,
                    "model": budget.models[family].name,
                    "reference": budget.models["IND"].name,
                    "metric": "F_B",
                    "mean_difference": (lower + upper) / 2 + shift,
                    "lower": lower + shift,
                    "upper": upper + shift,
                    "n_rows": 100,
                    "n_matches": 10,
                }
            )
        # Another score of the same pair must not be used.
        rows.append({**rows[-2], "metric": "J_B", "lower": -9.0, "upper": -8.0})
    return pd.DataFrame(rows)


def test_h1_outcome_reports_each_budget(val):
    outcome = h1_outcome(_paired_rows([UP, DOWN, AROUND, UP]), controls())
    assert outcome["outcome"] == MIXED and outcome["metric"] == "F_B"
    assert outcome["difference"] == "CYL minus IND"
    assert (outcome["n_above"], outcome["n_contains"], outcome["n_below"]) == (2, 1, 1)
    budgets = outcome["budgets"]
    assert [b["budget"] for b in budgets] == ["B1", "B2", "B3", "B4"]
    assert [b["q"] for b in budgets] == [71, 143, 287, 575]
    assert [b["model"] for b in budgets] == ["CYL-4", "CYL-8", "CYL-16", "CYL-32"]
    assert [b["interval"] for b in budgets] == [ABOVE, BELOW, CONTAINS, ABOVE]
    assert [b["better"] for b in budgets] == ["CYL-4", "IND-12", "neither", "CYL-32"]
    assert budgets[1]["lower"] == -0.03 and budgets[1]["upper"] == -0.01
    assert h1_outcome(_paired_rows([UP, UP, AROUND, UP]), controls())["outcome"] == HELPS
    assert (
        h1_outcome(_paired_rows([UP, DOWN, AROUND, AROUND]), controls())["outcome"] == DOES_NOT_HELP
    )
    missing = _paired_rows([UP, UP, UP, UP])
    missing = missing[~((missing["budget"] == "B3") & (missing["model"] == "CYL-16"))]
    with pytest.raises(ValueError, match="budget B3: expected one paired row"):
        h1_outcome(missing, controls())
    # On the synthetic files CYL is 0.3 nats better at every budget.
    assert val.h1["outcome"] == HELPS and val.h1["n_above"] == 4
    table = val.tables["table1_budgets"].set_index("model")
    assert val.h1["budgets"][2]["lower"] == table.loc["CYL-16", "F_B_minus_IND_lower"]
    assert val.h1["budgets"][2]["mean_difference"] == table.loc["CYL-16", "F_B_minus_IND"]


def test_h1_file_names_and_labels(val):
    c = controls()
    assert h1_stem("test", c) == "h1_verdict"
    assert h1_stem("val", c) == "h1_validation_preview"
    assert "verdict" not in h1_stem("val", c) and "verdict" not in h1_stem("external", c)
    bootstrap = {"n_resamples": N_RESAMPLES, "interval_level": LEVEL}
    final = h1_record(val.h1, "test", c, bootstrap)
    assert final["kind"] == "H1 verdict" and final["verdict"] == HELPS
    preview = h1_record(val.h1, "val", c, bootstrap)
    assert "verdict" not in preview and preview["preview_outcome"] == HELPS
    assert preview["kind"] == "validation preview, not the H1 verdict"
    assert "defined on the test split" in preview["note"]
    assert h1_text(final).startswith("H1 verdict (SPEC section 1): helps\n")
    text = h1_text(preview)
    assert text.startswith("VALIDATION PREVIEW, NOT THE H1 VERDICT.\n")
    assert "H1 verdict (" not in text and "Outcome of the rule on this split: helps" in text
    assert text.count("\n") > 8 and "CYL-16" in text and "IND-24" in text


# ----- files of one run ----------------------------------------------------------------


def test_validation_run_writes_all_files_and_no_verdict(results, val, tmp_path):
    root = tmp_path
    outputs = _write(val, root, results["repo"])
    tables_dir = root / "results" / "tables" / "main" / "val"
    figures_dir = root / "results" / "figures" / "main" / "val"
    expected = {tables_dir / name for name in VAL_FILES}
    expected |= {
        tables_dir / "h1_validation_preview.json",
        tables_dir / "h1_validation_preview.txt",
    }
    expected |= {figures_dir / name for name in FIGURE_FILES}
    assert set(outputs) == expected and all(file.stat().st_size > 0 for file in outputs)
    assert outputs[-1] == tables_dir / "metadata.json"
    # Nothing in the output folders is named as the verdict or as the external table.
    names = [file.name for file in (root / "results").rglob("*") if file.is_file()]
    assert not [name for name in names if "verdict" in name or "table3" in name]
    preview = json.loads((tables_dir / "h1_validation_preview.json").read_text())
    assert "verdict" not in preview and preview["split"] == "val"
    assert preview["kind"] == "validation preview, not the H1 verdict"
    assert preview["bootstrap"]["seed_keys"] == [51]
    assert not (root / "results" / "tables" / "main" / "test").exists()


def test_csv_files_are_not_rounded_and_latex_is(results, val, tmp_path):
    _write(val, tmp_path, results["repo"])
    tables_dir = tmp_path / "results" / "tables" / "main" / "val"
    for stem in ("table1_budgets", "tableS1_budgets_raw", "table2_equal_k", "table4_leak"):
        back = pd.read_csv(tables_dir / f"{stem}.csv")
        numbers = val.tables[stem].select_dtypes("number")
        pd.testing.assert_frame_equal(
            back[numbers.columns], numbers, check_exact=True, check_dtype=False
        )
    table = val.tables["table1_budgets"].set_index("model")
    tex = (tables_dir / "table1_budgets.tex").read_text()
    for command in ("\\begin{tabular}", "\\toprule", "\\midrule", "\\bottomrule", "\\end{tabular}"):
        assert command in tex
    assert tex.count("\\midrule") == 4 and tex.count("\\\\\n") == 21
    assert "% Table 1" in tex and "n = 60 passes, n_feasible = 60, 12 matches" in tex
    assert "$F_{B}$ & $\\Delta F_{B}$ \\\\" in tex
    line = next(row for row in tex.splitlines() if row.startswith("B2 & CYL-8"))
    cells = [cell.strip() for cell in line.removesuffix("\\\\").split("&")]
    assert len(cells) == 13 and cells[:3] == ["B2", "CYL-8", "143"]
    row = table.loc["CYL-8"]
    assert cells[11] == f"${row['F_B']:.3f}$"
    assert cells[12] == (
        f"${row['F_B_minus_IND']:.4f}$ [${row['F_B_minus_IND_lower']:.4f}$, "
        f"${row['F_B_minus_IND_upper']:.4f}$]"
    )
    reference = next(r for r in tex.splitlines() if r.startswith("B2 & IND-12"))
    assert reference.count("--") == 5
    gmm4 = next(r for r in tex.splitlines() if r.startswith("B2 & GMM4-10"))
    assert gmm4.count("--") == 4
    fits = (tables_dir / "table5_fits.tex").read_text()
    assert "kappa\\_max" in fits and "IND-8 & converged & no & 108" in fits
    for file in tables_dir.glob("*.tex"):
        assert "\\usepackage" not in file.read_text()


def test_metadata_records_seeds_config_code_and_inputs(results, val, tmp_path):
    outputs = _write(val, tmp_path, results["repo"])
    metadata = json.loads(outputs[-1].read_text())
    assert metadata["split"] == "val" and "not the H1 verdict" in metadata["kind"]
    assert metadata["master_seed"] == MASTER_SEED
    bootstrap = metadata["bootstrap"]
    assert bootstrap["n_resamples"] == N_RESAMPLES and bootstrap["interval_level"] == LEVEL
    assert bootstrap["seed_stream"] == "bootstrap"
    assert bootstrap["split_keys"] == {"val": 51, "test": 52, "external": 53}
    assert bootstrap["seed_keys"]["val"] == [51]
    assert bootstrap["seed_keys"]["val/competition 7"] == [51, 7]
    assert bootstrap["seed_spawn_keys"]["val/competition 7"] == [zlib.crc32(b"bootstrap"), 51, 7]
    assert metadata["pass_sets"]["val"] == {"n": 60, "n_feasible": 60, "n_matches": 12}
    assert metadata["git_commit"] == _git(results["repo"], "rev-parse", "HEAD")
    assert metadata["git_dirty"] is False
    assert metadata["identity_checks"]["largest_deviation"] < 1e-12
    assert metadata["config"]["report"]["seed_keys"]["val"] == 51
    assert len(metadata["config"]["main_sha256"]) == 64
    inputs = metadata["inputs_sha256"]
    assert len(inputs) == 4 * 24
    file = _paths(results["root"]).scores_file("CYL-8", "val")
    assert inputs[str(file)] == file_sha256(file)
    assert not [name for name in inputs if "__test" in name or "__external" in name]
    assert metadata["checks"]["fit_status"] == {"converged": controls().model_names}
    assert metadata["checks"]["quadrature_check_failed"] == []
    assert len(metadata["outputs"]) == len(outputs) - 1
    assert metadata["models"] == controls().model_names


def test_figure_numbers_are_those_of_the_tables(results, val, tmp_path):
    _write(val, tmp_path, results["repo"])
    figures_dir = tmp_path / "results" / "figures" / "main" / "val"
    forecast = pd.read_csv(figures_dir / "figure1_forecast_vs_parameters.csv")
    assert len(forecast) == 24 and set(forecast["metric"]) == {"F_B"}
    assert forecast.groupby("family").size().to_dict() == {
        "IND": 8,
        "CYL": 4,
        "HIERF": 4,
        "HIERI": 4,
        "GMM4": 4,
    }
    frames = results["tables"]["val"]
    row = forecast.set_index("model").loc["IND-32"]
    assert row["q"] == 383 and row["mean"] == pytest.approx(frames["IND-32"]["F_B"].mean())
    difference = pd.read_csv(figures_dir / "figure2_difference_by_budget.csv")
    assert list(dict.fromkeys(difference["metric"])) == ["A_B", "D_B", "L_B", "J_B", "F_B"]
    assert len(difference) == 20 and set(difference["model"]) == {
        f"CYL-{K}" for K in (4, 8, 16, 32)
    }
    table = val.tables["table1_budgets"].set_index("model")
    row = difference[(difference["metric"] == "D_B") & (difference["budget"] == "B3")].iloc[0]
    assert row["model"] == "CYL-16" and row["reference"] == "IND-24" and row["q_budget"] == 287
    assert row["mean_difference"] == table.loc["CYL-16", "D_B_minus_IND"]
    assert row["lower"] == table.loc["CYL-16", "D_B_minus_IND_lower"]
    assert row["upper"] == table.loc["CYL-16", "D_B_minus_IND_upper"]


# ----- the script ----------------------------------------------------------------------


def _script():
    spec = importlib.util.spec_from_file_location(
        "make_tables", ROOT / "scripts" / "05_make_tables.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


def test_script_builds_the_validation_and_the_test_outputs(results, tmp_path):
    root = tmp_path / "out"
    shutil.copytree(results["root"], root)
    repo = results["repo"]
    script = _script()
    arguments = ["--config", str(CONFIG), "--root", str(root), "--repo", str(repo)]
    with pytest.raises(SystemExit):
        script.main(arguments)
    script.main([*arguments, "--split", "val"])
    main_dir = root / "results" / "tables" / "main"
    assert (main_dir / "val" / "h1_validation_preview.json").exists()
    assert not list(main_dir.rglob("h1_verdict*")) and not (main_dir / "test").exists()
    # The tables use the bootstrap of the experiment config: 5,000 resamples.
    metadata = json.loads((main_dir / "val" / "metadata.json").read_text())
    assert metadata["bootstrap"]["n_resamples"] == 5000
    assert metadata["master_seed"] == MASTER_SEED

    script.main([*arguments, "--split", "test"])
    tables_dir = main_dir / "test"
    figures_dir = root / "results" / "figures" / "main" / "test"
    for name in [*VAL_FILES, *EXTERNAL_FILES, "h1_verdict.json", "h1_verdict.txt"]:
        assert (tables_dir / name).stat().st_size > 0, name
    for name in FIGURE_FILES:
        assert (figures_dir / name).stat().st_size > 0, name
    assert not list(tables_dir.glob("*preview*"))
    verdict = json.loads((tables_dir / "h1_verdict.json").read_text())
    assert verdict["kind"] == "H1 verdict" and verdict["verdict"] == HELPS
    assert verdict["split"] == "test" and verdict["bootstrap"]["seed_keys"] == [52]
    assert len(verdict["budgets"]) == 4 and verdict["bootstrap"]["n_resamples"] == 5000
    metadata = json.loads((tables_dir / "metadata.json").read_text())
    assert metadata["kind"] == "tables of the split of the H1 verdict"
    assert len(metadata["inputs_sha256"]) == 6 * 24
    assert metadata["bootstrap"]["seed_keys"]["external/competition 9"] == [53, 9]
    assert set(metadata["identity_checks"]["per_pass"]) == {"test", "external"}
    external = (tables_dir / "table3_external_competition43.tex").read_text()
    assert "Competition: FIFA World Cup 2018." in external and "Split: external." in external
    # The validation files are still there and were not touched by the test run.
    assert (main_dir / "val" / "h1_validation_preview.json").exists()


def test_test_split_needs_a_clean_git_tree(results, tmp_path):
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "a.py").write_text("x = 1\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "src/a.py")
    _git(repo, "commit", "-q", "-m", "first")
    script = _script()
    root = results["root"]
    arguments = ["--config", str(CONFIG), "--root", str(root), "--repo", str(repo)]
    (repo / "src" / "a.py").write_text("x = 2\n")
    with pytest.raises(SystemExit, match="clean git tree"):
        script.main([*arguments, "--split", "test"])
    _git(repo, "checkout", "-q", "src/a.py")
    (repo / "src" / "new.py").write_text("y = 1\n")
    with pytest.raises(SystemExit, match="clean git tree.*src/new.py"):
        script.main([*arguments, "--split", "test"])
    main_report.require_clean_code(results["repo"], "test")
    assert not (root / "results" / "tables").exists()


# ----- additions to the generic table code ---------------------------------------------


def test_score_set_select_and_subset(results):
    frames = {name: results["tables"]["val"][name] for name in ("IND-6", "CYL-4", "GMM4-5")}
    scores = score_set(frames, {"IND-6": 71})
    part = scores.select(["CYL-4", "IND-6"])
    assert part.models == ["CYL-4", "IND-6"] and part.n == 60
    assert part.n_params == {"CYL-4": None, "IND-6": 71}
    with pytest.raises(ValueError, match="not among the scored models"):
        scores.select(["CYL-8"])
    rows = (frames["IND-6"]["competition_id"] == 12).to_numpy()
    sub = scores.subset(rows)
    assert sub.n == 15 and sub.models == scores.models
    assert set(sub.passes["competition_id"]) == {12}
    np.testing.assert_array_equal(
        sub.values("CYL-4", "F_B"), frames["CYL-4"]["F_B"].to_numpy()[rows]
    )
    with pytest.raises(ValueError, match="boolean mask"):
        scores.subset(np.arange(60))


def test_read_score_set_reads_the_named_columns_only(results):
    paths = _paths(results["root"])
    files = {name: paths.scores_file(name, "val") for name in ("IND-6", "GMM4-5")}
    scores = read_score_set(files, columns=["F_B", "D_B", "log_G"])
    assert list(scores.scores["IND-6"].columns) == ["F_B", "D_B", "log_G"]
    assert list(scores.scores["GMM4-5"].columns) == ["F_B", "log_G"]
    assert scores.n == 60 and scores.has("IND-6", "D_B") and not scores.has("GMM4-5", "D_B")
    everything = read_score_set(files)
    assert "log_H" in everything.scores["IND-6"].columns
    loaded, summaries = load_split(controls(), paths, "val")
    assert "log_H" not in loaded.scores["IND-6"].columns
    assert loaded.n_params["GMM4-38"] == 569 and len(summaries) == 24


def test_budget_table_needs_all_models_of_the_budgets(results):
    frames = {name: results["tables"]["val"][name] for name in ("IND-6", "CYL-4")}
    with pytest.raises(ValueError, match="not among the scored models"):
        budget_table(score_set(frames), controls(), ["F_B"], seed_keys=(51,), **BOOTSTRAP)
