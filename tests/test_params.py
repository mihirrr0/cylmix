"""Free-parameter counts: known answers, the budget config, nesting and input checks."""

from pathlib import Path

import pytest
import yaml

from cylmix.params import FAMILIES, n_params

REPO_ROOT = Path(__file__).resolve().parents[1]
BUDGETS_PATH = REPO_ROOT / "configs" / "budgets.yaml"

# Budget table of the design, written out by hand so that the test does not depend
# on the config file. One (K, q) pair per budget B1..B4 for each family.
TARGET_Q = {"B1": 71, "B2": 143, "B3": 287, "B4": 575}
K_AND_Q = {
    "IND": [(6, 71), (12, 143), (24, 287), (48, 575)],
    "CYL": [(4, 71), (8, 143), (16, 287), (32, 575)],
    "HIERF": [(4, 71), (8, 143), (16, 287), (32, 575)],
    "HIERI": [(4, 71), (8, 143), (16, 287), (32, 575)],
    "GMM4": [(5, 74), (10, 149), (19, 284), (38, 569)],
}
# budget -> (target q, {family: (K, q)})
BUDGET_TABLE = {
    budget: (target, {family: pairs[i] for family, pairs in K_AND_Q.items()})
    for i, (budget, target) in enumerate(TARGET_Q.items())
}
EXACT_FAMILIES = ("IND", "CYL", "HIERF", "HIERI")

TABLE_CASES = [
    (budget, family, K, q)
    for budget, (_, row) in BUDGET_TABLE.items()
    for family, (K, q) in row.items()
]


@pytest.fixture(scope="module")
def budgets_config() -> dict:
    with BUDGETS_PATH.open() as f:
        return yaml.safe_load(f)


def test_table_covers_all_families_and_budgets():
    assert len(TABLE_CASES) == 20
    for _, row in BUDGET_TABLE.values():
        assert set(row) == set(FAMILIES)


@pytest.mark.parametrize(("budget", "family", "K", "q"), TABLE_CASES)
def test_budget_table_known_answers(budget, family, K, q):
    assert n_params(family, K, L=3) == q


@pytest.mark.parametrize("budget", list(BUDGET_TABLE))
def test_exact_families_hit_the_budget(budget):
    target, row = BUDGET_TABLE[budget]
    for family in EXACT_FAMILIES:
        K, _ = row[family]
        assert n_params(family, K) == target


@pytest.mark.parametrize("budget", list(BUDGET_TABLE))
def test_gmm4_within_five_percent_of_budget(budget):
    target, row = BUDGET_TABLE[budget]
    K, _ = row["GMM4"]
    q = n_params("GMM4", K)
    assert q != target
    assert abs(q - target) / target <= 0.05


def test_per_component_counts():
    # K = 1 has no free weight, so q is the per-component count c.
    assert n_params("IND", 1) == 11
    assert n_params("CYL", 1) == 17
    assert n_params("HIERF", 1, L=3) == 17
    assert n_params("HIERI", 1, L=3) == 17
    assert n_params("GMM4", 1) == 14


def test_default_L_is_three():
    for family in ("HIERF", "HIERI"):
        assert n_params(family, 8) == n_params(family, 8, L=3)


def test_L_only_matters_for_hier():
    for family in ("IND", "CYL", "GMM4"):
        assert n_params(family, 8, L=1) == n_params(family, 8, L=5)
    assert n_params("HIERF", 8, L=1) != n_params("HIERF", 8, L=5)


def test_hierf_and_hieri_share_one_count():
    for K in (1, 4, 8, 16, 32):
        for L in (1, 2, 3, 5):
            assert n_params("HIERF", K, L=L) == n_params("HIERI", K, L=L)


@pytest.mark.parametrize("K", [1, 2, 4, 6, 8, 12, 16, 24, 32, 48])
def test_nesting(K):
    # One direction component per parent is the independent model.
    assert n_params("HIERF", K, L=1) == n_params("IND", K)
    assert n_params("HIERI", K, L=1) == n_params("IND", K)
    # The cylindrical model adds the 3 x 2 regression matrix B to each component.
    assert n_params("CYL", K) - n_params("IND", K) == 6 * K


def test_returns_plain_int():
    assert type(n_params("CYL", 4)) is int


def test_config_has_all_budgets_and_families(budgets_config):
    assert list(budgets_config["budgets"]) == ["B1", "B2", "B3", "B4"]
    for entry in budgets_config["budgets"].values():
        assert set(entry["K"]) == set(FAMILIES)


def test_config_agrees_with_n_params(budgets_config):
    L = budgets_config["hier_children"]
    tolerance = budgets_config["gmm4_tolerance"]
    for entry in budgets_config["budgets"].values():
        target = entry["q"]
        for family in EXACT_FAMILIES:
            assert n_params(family, entry["K"][family], L=L) == target
        gmm4_q = n_params("GMM4", entry["K"]["GMM4"])
        assert gmm4_q == entry["gmm4_q"]
        assert abs(gmm4_q - target) / target <= tolerance


def test_config_agrees_with_table(budgets_config):
    assert budgets_config["hier_children"] == 3
    assert budgets_config["gmm4_tolerance"] == 0.05
    for budget, (target, row) in BUDGET_TABLE.items():
        entry = budgets_config["budgets"][budget]
        assert entry["q"] == target
        assert entry["K"] == {family: K for family, (K, _) in row.items()}
        assert entry["gmm4_q"] == row["GMM4"][1]


def test_config_equal_k_ablation(budgets_config):
    ablation = budgets_config["equal_k_ablation"]
    assert ablation["CYL"] == [4, 8, 16, 32]
    assert ablation["IND"] == [4, 6, 8, 12, 16, 24, 32, 48]
    # IND is fitted at every K that the ablation or a budget needs.
    budget_ind = [entry["K"]["IND"] for entry in budgets_config["budgets"].values()]
    assert set(ablation["IND"]) == set(ablation["CYL"]) | set(budget_ind)


@pytest.mark.parametrize("family", ["", "ind", "HIER", "GMM", "VMM", "cyl "])
def test_unknown_family_raises(family):
    with pytest.raises(ValueError, match="unknown family"):
        n_params(family, 4)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("K", [0, -1])
def test_bad_K_raises(family, K):
    with pytest.raises(ValueError, match="K must be"):
        n_params(family, K)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("L", [0, -2])
def test_bad_L_raises(family, L):
    with pytest.raises(ValueError, match="L must be"):
        n_params(family, 4, L=L)
