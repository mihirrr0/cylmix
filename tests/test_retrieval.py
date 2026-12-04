"""Player retrieval: style vectors, ranks with ties, metrics and the bootstrap (SPEC 7.4 (b))."""

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import cdist

from cylmix.decision import retrieval
from cylmix.decision import retrieval_tables as tables
from cylmix.models import CYL, GMM4, HIER, IND
from cylmix.pitch import PITCH_LENGTH, PITCH_WIDTH, ZONES_X, ZONES_Y
from cylmix.seeds import stream
from model_helpers import random_cyl, random_gmm4, random_hier, random_ind

MASTER_SEED = 20261115
TOP_K = (1, 3, 5, 10)


def _passes(rng, n, n_players):
    """Pass-like rows, a player id for each, and every player with at least one pass."""
    z = np.column_stack(
        [rng.uniform(1, 104, n), rng.uniform(1, 67, n), np.log(rng.uniform(2, 40, n))]
    )
    theta = rng.uniform(-np.pi, np.pi, n)
    ids = np.concatenate([np.arange(n_players), rng.integers(0, n_players, n - n_players)])
    return z, theta, 1000 + 7 * rng.permutation(ids)


# ----- style vectors -------------------------------------------------------------------


@pytest.mark.parametrize("make", [random_ind, random_cyl, random_gmm4])
def test_style_vector_is_the_mean_responsibility_of_the_passes_of_a_player(make):
    rng = np.random.default_rng(3)
    model = make(rng, 5)
    z, theta, ids = _passes(rng, 700, 23)
    players, codes = retrieval.player_index(ids)
    # A chunk size that does not divide the number of passes.
    vectors = retrieval.style_vectors(model, z, theta, codes, players.shape[0], chunk_rows=64)

    frame = pd.DataFrame(model.responsibilities(z, theta)).assign(player=ids)
    expected = frame.groupby("player").mean().sort_index()
    assert vectors.shape == (23, 5) and retrieval.style_dimension(model) == 5
    np.testing.assert_array_equal(players, expected.index.to_numpy())
    np.testing.assert_allclose(vectors, expected.to_numpy(), rtol=0, atol=1e-13)
    np.testing.assert_allclose(vectors.sum(axis=1), 1.0, rtol=0, atol=1e-12)
    # One block of all rows gives the same numbers.
    whole = retrieval.style_vectors(model, z, theta, codes, players.shape[0], chunk_rows=10_000)
    np.testing.assert_allclose(vectors, whole, rtol=0, atol=1e-13)


def test_hier_vectors_have_the_leaves_and_their_sums_are_the_parents():
    rng = np.random.default_rng(4)
    model = random_hier(rng, 4, n_children=3)
    z, theta, ids = _passes(rng, 600, 17)
    players, codes = retrieval.player_index(ids)
    vectors = retrieval.style_vectors(model, z, theta, codes, players.shape[0], chunk_rows=100)

    assert isinstance(model, HIER) and retrieval.style_dimension(model) == 12
    assert vectors.shape == (17, 12)
    np.testing.assert_allclose(vectors.sum(axis=1), 1.0, rtol=0, atol=1e-12)
    # Leaves of parent j are the entries 3 j, 3 j + 1, 3 j + 2.
    parents = pd.DataFrame(model.responsibilities(z, theta)).assign(player=ids)
    parents = parents.groupby("player").mean().sort_index().to_numpy()
    np.testing.assert_allclose(vectors.reshape(17, 4, 3).sum(axis=2), parents, rtol=0, atol=1e-12)
    # Each leaf by its formula: r_nj pi_jk vM_jk / sum_k' pi_jk' vM_jk'.
    one = retrieval.pass_vectors(model, z, theta)
    np.testing.assert_allclose(
        one, model.leaf_responsibilities(z, theta).reshape(600, 12), rtol=0, atol=0
    )
    np.testing.assert_allclose(one.sum(axis=1), 1.0, rtol=0, atol=1e-12)


@pytest.mark.parametrize("family", ["IND", "CYL", "GMM4"])
def test_one_component_gives_vectors_equal_to_one_and_every_rank_is_n(family):
    rng = np.random.default_rng(5)
    model = {"IND": random_ind, "CYL": random_cyl, "GMM4": random_gmm4}[family](rng, 1)
    assert isinstance(model, {"IND": IND, "CYL": CYL, "GMM4": GMM4}[family])
    z, theta, ids = _passes(rng, 400, 9)
    players, codes = retrieval.player_index(ids)
    gallery = retrieval.style_vectors(model, z, theta, codes, players.shape[0], chunk_rows=128)
    z2, theta2, ids2 = _passes(rng, 300, 9)
    queries = retrieval.style_vectors(
        model, z2, theta2, retrieval.player_index(ids2)[1], 9, chunk_rows=128
    )
    np.testing.assert_array_equal(gallery, np.ones((9, 1)))
    np.testing.assert_array_equal(queries, np.ones((9, 1)))
    # All distances are 0, and a tie counts against the player.
    ranks = retrieval.retrieval_ranks(queries, gallery)
    np.testing.assert_array_equal(ranks, np.full(9, 9))
    metrics = retrieval.retrieval_metrics(ranks, TOP_K)
    assert [metrics[name] for name in ("top1", "top3", "top5", "top10")] == [0.0, 0.0, 0.0, 1.0]
    assert metrics["mrr"] == pytest.approx(1 / 9, rel=1e-14)


def test_every_player_of_the_index_needs_a_pass():
    with pytest.raises(ValueError, match="at least one pass"):
        retrieval.pass_counts(np.array([0, 0, 2]), 3)
    with pytest.raises(ValueError, match="at least one pass"):
        retrieval.heatmap_vectors(np.array([[1.0, 1.0]]), np.array([0]), 2)


def test_heatmap_vector_is_the_share_of_the_passes_in_each_start_zone():
    rng = np.random.default_rng(6)
    n = 900
    start = np.column_stack([rng.uniform(0, PITCH_LENGTH, n), rng.uniform(0, PITCH_WIDTH, n)])
    ids = rng.integers(0, 6, n)
    players, codes = retrieval.player_index(ids)
    vectors = retrieval.heatmap_vectors(start, codes, players.shape[0])
    assert vectors.shape == (6, 192)
    np.testing.assert_allclose(vectors.sum(axis=1), 1.0, rtol=0, atol=1e-12)
    x_edges = np.linspace(0, PITCH_LENGTH, ZONES_X + 1)
    y_edges = np.linspace(0, PITCH_WIDTH, ZONES_Y + 1)
    for p in range(6):
        rows = start[ids == players[p]]
        cells, _, _ = np.histogram2d(rows[:, 0], rows[:, 1], bins=[x_edges, y_edges])
        # Zone index = 12 i_x + i_y, the row-major order of the (16, 12) histogram.
        np.testing.assert_allclose(vectors[p], cells.ravel() / len(rows), rtol=0, atol=1e-15)
    # A hand-made case: 3 of 4 passes in the zone of the origin, 1 in the last zone.
    hand = retrieval.heatmap_vectors(
        np.array([[1.0, 1.0], [2.0, 3.0], [0.0, 0.0], [105.0, 68.0]]), np.zeros(4, dtype=int), 1
    )
    assert hand[0, 0] == 0.75 and hand[0, 191] == 0.25 and hand.sum() == 1.0
    with pytest.raises(ValueError, match="off the pitch"):
        retrieval.heatmap_vectors(np.array([[-1.0, 5.0]]), np.array([0]), 1)


def test_player_index_sorts_the_ids():
    players, codes = retrieval.player_index([30, 10, 30, 20, 10])
    np.testing.assert_array_equal(players, [10, 20, 30])
    np.testing.assert_array_equal(codes, [2, 0, 2, 1, 0])
    assert players.dtype == np.int64


# ----- ranks ---------------------------------------------------------------------------


def test_l1_distances_against_scipy():
    rng = np.random.default_rng(7)
    queries, gallery = rng.dirichlet(np.ones(9), 37), rng.dirichlet(np.ones(9), 41)
    expected = cdist(queries, gallery, metric="cityblock")
    for chunk in (1, 8, 64):
        np.testing.assert_allclose(
            retrieval.l1_distances(queries, gallery, chunk), expected, rtol=0, atol=1e-14
        )
    with pytest.raises(ValueError, match="same dimension"):
        retrieval.l1_distances(queries, gallery[:, :5])


def test_ranks_of_a_hand_made_case_with_ties():
    # One number per player, so the L1 distance is the absolute difference.
    gallery = np.array([[0.0], [1.0], [2.0], [4.0], [4.0]])
    queries = np.array([[0.0], [1.5], [3.0], [4.0], [0.5]])
    # Player 0: own distance 0, nobody as close                          -> rank 1.
    # Player 1: own distance 0.5, player 2 also at 0.5 (tie)             -> rank 2.
    # Player 2: own distance 1, players 3 and 4 also at 1 (ties)         -> rank 3.
    # Player 3: own distance 0, player 4 holds the same gallery vector   -> rank 2.
    # Player 4: own distance 3.5; 0 (0.5), 1 (0.5), 2 (1.5), 3 (3.5)     -> rank 5.
    ranks = retrieval.retrieval_ranks(queries, gallery)
    np.testing.assert_array_equal(ranks, [1, 2, 3, 2, 5])
    distances = retrieval.l1_distances(queries, gallery)
    np.testing.assert_array_equal(retrieval.ranks_from_distances(distances), ranks)
    # The rule of the SPEC, written as a loop.
    for q in range(5):
        others = [g for g in range(5) if g != q and distances[q, g] <= distances[q, q]]
        assert ranks[q] == 1 + len(others)

    metrics = retrieval.retrieval_metrics(ranks, (1, 2, 3))
    assert metrics["top1"] == pytest.approx(1 / 5)
    assert metrics["top2"] == pytest.approx(3 / 5)
    assert metrics["top3"] == pytest.approx(4 / 5)
    assert metrics["mrr"] == pytest.approx((1 + 1 / 2 + 1 / 3 + 1 / 2 + 1 / 5) / 5)
    scores = retrieval.player_scores(ranks, (1, 2, 3))
    np.testing.assert_array_equal(scores[:, 0], [1, 0, 0, 0, 0])
    np.testing.assert_array_equal(scores[:, 1], [1, 1, 0, 1, 0])
    np.testing.assert_allclose(scores[:, 3], 1 / ranks)
    assert retrieval.metric_names((1, 2, 3)) == ["top1", "top2", "top3", "mrr"]


def test_own_column_of_a_query_can_be_any_gallery_column():
    distances = np.array([[3.0, 1.0, 2.0], [0.5, 0.5, 9.0]])
    np.testing.assert_array_equal(
        retrieval.ranks_from_distances(distances, np.array([2, 0])), [2, 2]
    )
    np.testing.assert_array_equal(
        retrieval.ranks_from_distances(distances, np.array([1, 2])), [1, 3]
    )
    with pytest.raises(ValueError, match="gallery column"):
        retrieval.ranks_from_distances(distances, np.array([0, 3]))
    with pytest.raises(ValueError, match="same players"):
        retrieval.retrieval_ranks(np.ones((3, 2)), np.ones((4, 2)))
    with pytest.raises(ValueError, match="positive integers"):
        retrieval.player_scores(np.array([0, 1]), (1,))


def test_gallery_against_itself_is_all_top_1():
    rng = np.random.default_rng(8)
    model = random_cyl(rng, 6)
    z, theta, ids = _passes(rng, 3000, 60)
    players, codes = retrieval.player_index(ids)
    gallery = retrieval.style_vectors(model, z, theta, codes, players.shape[0], chunk_rows=500)
    ranks = retrieval.retrieval_ranks(gallery, gallery)
    np.testing.assert_array_equal(ranks, np.ones(60, dtype=int))
    assert retrieval.retrieval_metrics(ranks, TOP_K) == {
        "top1": 1.0,
        "top3": 1.0,
        "top5": 1.0,
        "top10": 1.0,
        "mrr": 1.0,
    }
    # A copy of a player in the gallery is a tie, and it counts against both.
    doubled = np.vstack([gallery, gallery[:1]])
    ranks = retrieval.retrieval_ranks(doubled, doubled)
    np.testing.assert_array_equal(ranks, [2, *np.ones(59, dtype=int), 2])


def test_random_vectors_are_at_chance():
    n, dimension, replicates = 120, 16, 400
    values = np.empty((replicates, 3))
    for r in range(replicates):
        rng = np.random.default_rng(stream(MASTER_SEED, "test-random-vectors", r))
        gallery = retrieval.random_vectors(n, dimension, rng)
        queries = retrieval.random_vectors(n, dimension, rng)
        ranks = retrieval.retrieval_ranks(queries, gallery)
        metrics = retrieval.retrieval_metrics(ranks, (1, 10))
        values[r] = [metrics["top1"], metrics["top10"], metrics["mrr"]]
    mean = values.mean(axis=0)
    error = values.std(axis=0, ddof=1) / np.sqrt(replicates)
    harmonic = sum(1 / r for r in range(1, n + 1))
    chance = np.array([1 / n, 10 / n, harmonic / n])
    assert retrieval.chance_mrr(n) == pytest.approx(harmonic / n, rel=1e-14)
    assert np.all(np.abs(mean - chance) < 4 * error)
    # The standard errors are small against the values, so the check has force.
    assert np.all(error < 0.1 * chance)
    assert retrieval.chance_mrr(1) == 1.0 and retrieval.chance_mrr(2) == 0.75

    vectors = retrieval.random_vectors(50, 7, np.random.default_rng(1))
    assert vectors.shape == (50, 7) and np.all(vectors >= 0)
    np.testing.assert_allclose(vectors.sum(axis=1), 1.0, rtol=0, atol=1e-12)


def test_players_with_a_style_are_found():
    # Each player passes from his own area: the heat map and a model must find him.
    rng = np.random.default_rng(9)
    n_players, per_player = 30, 150
    centres = np.column_stack([rng.uniform(10, 95, n_players), rng.uniform(8, 60, n_players)])

    def split():
        ids = np.repeat(np.arange(n_players), per_player)
        start = centres[ids] + rng.normal(scale=4.0, size=(ids.size, 2))
        start = np.clip(start, [0.5, 0.5], [104.5, 67.5])
        z = np.column_stack([start, np.log(rng.uniform(3, 30, ids.size))])
        return z, rng.uniform(-np.pi, np.pi, ids.size), ids

    # Eight components in a row along the pitch, the same in all other respects.
    means = np.column_stack([np.linspace(8, 97, 8), np.full(8, 34.0), np.full(8, 2.5)])
    cov = np.tile(np.diag([60.0, 300.0, 0.5]), (8, 1, 1))
    model = IND(np.full(8, 1 / 8), means, cov, np.zeros(8), np.full(8, 0.5))
    found = {}
    for name in ("model", "heatmap"):
        vectors = []
        for z, theta, ids in (split(), split()):
            codes = retrieval.player_index(ids)[1]
            if name == "model":
                vectors.append(retrieval.style_vectors(model, z, theta, codes, n_players, 1000))
            else:
                vectors.append(retrieval.heatmap_vectors(z[:, :2], codes, n_players))
        found[name] = retrieval.retrieval_metrics(retrieval.retrieval_ranks(*vectors[::-1]), (1, 5))
    assert found["heatmap"]["top1"] > 0.8
    # Chance for the top-5 is 5 / 30.
    assert found["model"]["top5"] > 3 * 5 / n_players
    assert found["model"]["mrr"] > 3 * retrieval.chance_mrr(n_players)


# ----- players -------------------------------------------------------------------------


def test_eligible_players_by_hand():
    gallery_ids = np.array([1, 2, 3, 4, 5])
    gallery_passes = np.array([300, 299, 800, 300, 1000])
    query_ids = np.array([1, 2, 3, 5, 9])
    query_passes = np.array([100, 500, 99, 250, 900])
    # 2: too few gallery passes; 3: too few query passes; 4: not in the query split;
    # 9: not in the gallery split.
    eligible = retrieval.eligible_players(
        gallery_ids, gallery_passes, query_ids, query_passes, 300, 100
    )
    np.testing.assert_array_equal(eligible, [1, 5])
    assert eligible.dtype == np.int64
    np.testing.assert_array_equal(retrieval.positions(gallery_ids, eligible), [0, 4])
    np.testing.assert_array_equal(retrieval.positions(query_ids, eligible), [0, 3])
    for wanted in ([6], [0], [4, 7]):
        with pytest.raises(ValueError, match="not in the list"):
            retrieval.positions(gallery_ids, np.array(wanted))


# ----- bootstrap -----------------------------------------------------------------------


def test_bootstrap_is_reproducible_from_the_seed():
    seed = stream(MASTER_SEED, "scouting-retrieval", 1)
    counts = retrieval.draw_player_counts(40, 300, seed)
    again = retrieval.draw_player_counts(40, 300, stream(MASTER_SEED, "scouting-retrieval", 1))
    other = retrieval.draw_player_counts(40, 300, stream(MASTER_SEED, "scouting-retrieval", 2))
    np.testing.assert_array_equal(counts, again)
    assert not np.array_equal(counts, other)
    assert counts.shape == (300, 40)
    # Each resample draws as many players as there are.
    np.testing.assert_array_equal(counts.sum(axis=1), np.full(300, 40))

    values = np.random.default_rng(1).uniform(size=(40, 3))
    first = retrieval.bootstrap_means(values, counts, 0.95)
    second = retrieval.bootstrap_means(values, again, 0.95)
    for a, b in zip(first, second, strict=True):
        np.testing.assert_array_equal(a, b)


def test_bootstrap_by_a_second_path():
    n, n_resamples = 25, 200
    seed = stream(MASTER_SEED, "scouting-retrieval", 1, 11)
    values = np.random.default_rng(2).normal(size=n)
    counts = retrieval.draw_player_counts(n, n_resamples, seed)
    mean, lower, upper = retrieval.bootstrap_means(values, counts, 0.9)

    drawn = np.random.default_rng(stream(MASTER_SEED, "scouting-retrieval", 1, 11)).integers(
        0, n, size=(n_resamples, n)
    )
    replicates = np.array([values[row].mean() for row in drawn])
    np.testing.assert_allclose(retrieval.resampled_means(values, counts), replicates, atol=1e-13)
    assert mean == pytest.approx(values.mean(), abs=1e-15)
    assert lower == pytest.approx(np.quantile(replicates, 0.05), abs=1e-13)
    assert upper == pytest.approx(np.quantile(replicates, 0.95), abs=1e-13)
    assert lower < mean < upper


def test_paired_difference_uses_the_same_drawn_players():
    rng = np.random.default_rng(3)
    n = 60
    counts = retrieval.draw_player_counts(n, 500, stream(MASTER_SEED, "scouting-retrieval", 1))
    reference = rng.uniform(size=(n, 2))
    # The model is better by the same amount for every player.
    model = reference + np.array([0.25, 0.0])
    mean, lower, upper = retrieval.bootstrap_means(model - reference, counts, 0.95)
    np.testing.assert_allclose(mean, [0.25, 0.0], atol=1e-15)
    np.testing.assert_allclose(lower, [0.25, 0.0], atol=1e-14)
    np.testing.assert_allclose(upper, [0.25, 0.0], atol=1e-14)
    # The replicate of the difference is the difference of the replicates.
    np.testing.assert_allclose(
        retrieval.resampled_means(model - reference, counts),
        retrieval.resampled_means(model, counts) - retrieval.resampled_means(reference, counts),
        atol=1e-13,
    )
    with pytest.raises(ValueError, match="same number of players"):
        retrieval.resampled_means(np.ones(n + 1), counts)
    with pytest.raises(ValueError, match="level"):
        retrieval.percentile_interval(np.ones(5), 1.0)
    with pytest.raises(ValueError, match="at least 1"):
        retrieval.draw_player_counts(0, 10, stream(MASTER_SEED, "scouting-retrieval"))


# ----- tables --------------------------------------------------------------------------


def _counts(n):
    return retrieval.draw_player_counts(n, 400, stream(MASTER_SEED, "scouting-retrieval", 1))


def test_level_record_and_latex():
    ranks = np.array([1, 2, 1, 7, 30, 1, 4, 12])
    scores = retrieval.player_scores(ranks, TOP_K)
    metrics = retrieval.metric_names(TOP_K)
    row = {
        "pool": "all",
        "block": "B1",
        "row": "CYL-4",
        "kind": "model",
        "family": "CYL",
        "K": 4,
        "q": 71,
        "dimension": 4,
    }
    record = tables.level_record(row, scores, _counts(8), 0.95, metrics)
    assert record["n_players"] == 8
    assert record["top1"] == pytest.approx(3 / 8) and record["top10"] == pytest.approx(6 / 8)
    assert record["mrr"] == pytest.approx(np.mean(1 / ranks))
    for metric in metrics:
        assert record[f"{metric}_lower"] <= record[metric] <= record[f"{metric}_upper"]
    heat = {**row, "block": "reference", "row": "heatmap", "kind": "heatmap", "family": None}
    heat.update(K=None, q=None, dimension=192)
    other = tables.level_record(heat, scores[::-1], _counts(8), 0.95, metrics)
    table = tables.level_table([record, other], metrics)
    assert list(table.columns) == tables.level_columns(metrics)
    assert table["K"].isna().tolist() == [False, True]

    text = tables.level_latex(
        table, metrics, metrics, {"heatmap": "zone heat map"}, 1, 3, ["A note."]
    )
    lines = text.splitlines()
    assert lines[0] == "% A note."
    assert "Block & Vector & dim & $N$ & Top-1 & Top-3 & Top-5 & Top-10 & MRR \\\\" in lines
    cyl = next(line for line in lines if line.startswith("B1 & CYL-4 & 4 & 8 & $37.5$ [$"))
    assert cyl.count("[") == 5
    assert any(line.startswith("reference & zone heat map & 192 & 8 &") for line in lines)
    # Two blocks: two rules between the header and the end.
    assert lines.count("\\midrule") == 2
    short = tables.level_latex(table, metrics, ["mrr"], {}, 1, 3, [], by_pool=True)
    assert next(line for line in short.splitlines() if "CYL-4" in line).count("[") == 1
    assert "Pool & Vector" in short


def test_row_of_a_mean_over_draws_has_a_standard_error_and_no_interval():
    metrics = retrieval.metric_names(TOP_K)
    rng = np.random.default_rng(stream(MASTER_SEED, "test-retrieval-draws"))
    draws = rng.uniform(0.0, 0.02, size=(50, len(metrics)))
    row = {"pool": "all", "block": "reference", "row": "random", "kind": "random", "dimension": 16}
    record = tables.draws_record(row, draws, 721, metrics)
    assert record["n_players"] == 721
    for i, metric in enumerate(metrics):
        assert record[metric] == pytest.approx(np.mean(draws[:, i]))
        # sd / sqrt(R) with the sample standard deviation, by its formula.
        spread = np.sqrt(((draws[:, i] - draws[:, i].mean()) ** 2).sum() / 49)
        assert record[f"{metric}_se"] == pytest.approx(spread / np.sqrt(50))
        assert f"{metric}_lower" not in record and f"{metric}_upper" not in record
    for bad in (draws[:1], draws[:, :2], draws[:, 0]):
        with pytest.raises(ValueError, match="at least 2 rows"):
            tables.draws_record(row, bad, 721, metrics)

    model = {**row, "block": "B1", "row": "CYL-4", "kind": "model", "dimension": 4}
    scores = retrieval.player_scores(np.array([1, 2, 1, 7, 30, 1, 4, 12]), TOP_K)
    table = tables.level_table(
        [tables.level_record(model, scores, _counts(8), 0.95, metrics), record], metrics
    )
    assert table.columns[-len(metrics) :].tolist() == [f"{metric}_se" for metric in metrics]
    assert table["mrr_se"].isna().tolist() == [True, False]
    assert table["mrr_lower"].isna().tolist() == [False, True]

    text = tables.level_latex(table, metrics, metrics, {}, 1, 3, [], draws_decimals=(2, 4))
    line = next(line for line in text.splitlines() if line.startswith("reference & random"))
    cells = [cell.strip(" \\") for cell in line.split("&")[4:]]
    assert cells[0] == f"${100 * record['top1']:.2f} \\pm {100 * record['top1_se']:.2f}$"
    assert cells[-1] == f"${record['mrr']:.4f} \\pm {record['mrr_se']:.4f}$"
    assert "[" not in line
    # The other rows keep their intervals and their decimals.
    assert next(line for line in text.splitlines() if "CYL-4" in line).count("[") == 5
    # Without an interval column the mean is printed alone.
    short = tables.level_latex(table, metrics, ["mrr"], {}, 1, 3, [], draws_decimals=(2, 4))
    line = next(line for line in short.splitlines() if line.startswith("reference & random"))
    assert line.count("\\pm") == 1 and f"${100 * record['top1']:.2f}$" in line


def test_paired_records_and_latex():
    rng = np.random.default_rng(4)
    reference = retrieval.player_scores(rng.integers(1, 40, 50), TOP_K)
    model = retrieval.player_scores(rng.integers(1, 12, 50), TOP_K)
    metrics = retrieval.metric_names(TOP_K)
    pair = {"pool": "all", "comparison": "within", "budget": "B1"}
    pair.update(model="CYL-4", reference="IND-6")
    records = tables.paired_records(pair, model, reference, _counts(50), 0.95, metrics)
    assert [record["metric"] for record in records] == metrics
    by_metric = {record["metric"]: record for record in records}
    mrr = by_metric["mrr"]
    assert mrr["difference"] == pytest.approx(mrr["model_value"] - mrr["reference_value"])
    assert mrr["model_value"] == pytest.approx(model[:, -1].mean())
    assert mrr["lower"] < mrr["difference"] < mrr["upper"]
    assert mrr["interval"] == "above 0" and mrr["n_players"] == 50
    same = tables.paired_records(pair, model, model, _counts(50), 0.95, metrics)
    assert all(r["difference"] == 0 and r["interval"] == "contains 0" for r in same)

    heat = {**pair, "comparison": "heat", "budget": None, "reference": "heatmap"}
    table = tables.paired_table(
        [*records, *tables.paired_records(heat, model, reference, _counts(50), 0.95, metrics)]
    )
    assert list(table.columns) == tables.PAIRED_COLUMNS and len(table) == 2 * len(metrics)
    text = tables.paired_latex(table, ["top1", "mrr"], {"heatmap": "zone heat map"}, 1, 3, [])
    lines = text.splitlines()
    assert "Budget & Model & Reference & $\\Delta$ Top-1 & $\\Delta$ MRR \\\\" in lines
    assert any(line.startswith("B1 & CYL-4 & IND-6 & $") for line in lines)
    assert any(line.startswith(" & CYL-4 & zone heat map & $") for line in lines)
    top1 = 100 * by_metric["top1"]["difference"]
    assert f"${top1:.1f}$ [" in text


def test_seed_table_and_spread():
    rng = np.random.default_rng(5)
    metrics = retrieval.metric_names(TOP_K)
    main = retrieval.player_scores(rng.integers(1, 20, 30), TOP_K)
    second = retrieval.player_scores(rng.integers(1, 20, 30), TOP_K)
    rows = [
        tables.seed_record(
            {"model": name, "family": "IND", "K": 6, "dimension": 6},
            main,
            other,
            _counts(30),
            0.95,
            metrics,
        )
        for name, other in (("IND-6", second), ("IND-12", main))
    ]
    table = tables.seed_table(rows, metrics)
    assert list(table.columns) == tables.seed_columns(metrics)
    first = table.iloc[0]
    assert first["mrr_main"] == pytest.approx(main[:, -1].mean())
    assert first["mrr_second"] == pytest.approx(second[:, -1].mean())
    assert first["mrr_difference"] == pytest.approx(first["mrr_second"] - first["mrr_main"])
    assert table.iloc[1]["top1_difference"] == 0.0
    spread = tables.seed_spread(table, metrics)
    assert spread["mrr"]["max_abs_difference"] == pytest.approx(abs(first["mrr_difference"]))
    assert spread["mrr"]["min_difference"] <= 0.0 <= spread["mrr"]["max_difference"]
    text = tables.seed_latex(table, ["top1", "mrr"], 1, 3, ["Second fits."])
    assert "Model & dim & $N$ & Top-1, main & Top-1, second & $\\Delta$ Top-1" in text
    assert text.count("IND-") == 2
    assert tables.seed_spread(tables.seed_table([], metrics), metrics) == {}
