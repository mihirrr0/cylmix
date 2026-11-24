"""Paired match-cluster bootstrap: plain-loop reference, seeds, invariances, coverage, errors."""

import time
from pathlib import Path

import numpy as np
import pytest
import yaml

from cylmix.seeds import stream
from cylmix.stats import (
    DEFAULT_LEVEL,
    DEFAULT_N_RESAMPLES,
    STREAM_NAME,
    bootstrap_mean_difference,
    draw_match_indices,
    match_totals,
    paired_bootstrap,
    paired_difference,
    resampled_statistics,
)

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "experiment.yaml"
MASTER_SEED = 20261115


def make_passes(
    rng: np.random.Generator,
    matches_per_competition: dict[int, int],
    mean_passes: float = 6.0,
    match_effect_sd: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic per-pass differences with a match effect, in shuffled row order.

    Match ids are not contiguous and are not sorted by competition, so a wrong assumption
    about the id layout shows up.
    """
    n_matches = sum(matches_per_competition.values())
    ids = rng.permutation(np.arange(1000, 1000 + 7 * n_matches, 7))
    difference, match_ids, competition_ids = [], [], []
    position = 0
    for competition, n in matches_per_competition.items():
        for match in ids[position : position + n]:
            size = 1 + rng.poisson(mean_passes)
            effect = match_effect_sd * rng.standard_normal()
            difference.append(0.2 + effect + rng.standard_normal(size))
            match_ids.append(np.full(size, match))
            competition_ids.append(np.full(size, competition))
        position += n
    order = rng.permutation(sum(d.size for d in difference))
    return (
        np.concatenate(difference)[order],
        np.concatenate(match_ids)[order],
        np.concatenate(competition_ids)[order],
    )


def plain_loop_replicates(
    difference: np.ndarray,
    match_ids: np.ndarray,
    competition_ids: np.ndarray,
    n_resamples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """The bootstrap on the raw passes, one resample and one drawn match at a time.

    Draw order: competitions ascending; for each, one integer matrix
    (n_resamples, matches of the competition) of positions in its ascending match list.
    """
    competitions = sorted(set(competition_ids.tolist()))
    match_lists = {c: sorted(set(match_ids[competition_ids == c].tolist())) for c in competitions}
    draws = {
        c: rng.integers(0, len(match_lists[c]), size=(n_resamples, len(match_lists[c])))
        for c in competitions
    }
    replicates = []
    for b in range(n_resamples):
        total, n_passes = 0.0, 0
        for c in competitions:
            for position in draws[c][b]:
                rows = difference[match_ids == match_lists[c][position]]
                total += float(rows.sum())
                n_passes += rows.size
        replicates.append(total / n_passes)
    return np.array(replicates)


@pytest.fixture
def small_case() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return make_passes(np.random.default_rng(11), {12: 4, 2: 3, 7: 5})


def test_defaults_equal_the_bootstrap_block_of_the_config():
    with CONFIG_PATH.open() as f:
        config = yaml.safe_load(f)
    assert config["bootstrap"]["n_resamples"] == DEFAULT_N_RESAMPLES
    assert config["bootstrap"]["interval_level"] == DEFAULT_LEVEL
    assert config["master_seed"] == MASTER_SEED


def test_replicates_and_interval_equal_a_plain_loop_with_the_same_draws(small_case):
    difference, match_ids, competition_ids = small_case
    n_resamples = 300
    seed = stream(MASTER_SEED, STREAM_NAME, 3)
    reference = plain_loop_replicates(
        difference, match_ids, competition_ids, n_resamples, np.random.default_rng(seed)
    )

    totals = match_totals(difference, match_ids, competition_ids)
    ours = resampled_statistics(totals, n_resamples, np.random.default_rng(seed))
    np.testing.assert_allclose(ours, reference, rtol=0, atol=1e-12)

    result = bootstrap_mean_difference(
        difference,
        match_ids,
        competition_ids,
        master_seed=MASTER_SEED,
        seed_keys=(3,),
        n_resamples=n_resamples,
        level=0.9,
    )
    lower, upper = np.quantile(reference, [0.05, 0.95])
    assert result.lower == pytest.approx(lower, abs=1e-12)
    assert result.upper == pytest.approx(upper, abs=1e-12)
    assert result.lower < result.mean_difference < result.upper


def test_result_records_the_sizes_the_level_and_the_seed(small_case):
    difference, match_ids, competition_ids = small_case
    result = bootstrap_mean_difference(
        difference, match_ids, competition_ids, master_seed=MASTER_SEED, seed_keys=(4, 1)
    )
    assert result.mean_difference == pytest.approx(difference.mean(), abs=1e-13)
    assert result.n_passes == difference.size
    assert result.n_matches == 12
    assert result.n_resamples == DEFAULT_N_RESAMPLES
    assert result.level == DEFAULT_LEVEL
    seed = stream(MASTER_SEED, "bootstrap", 4, 1)
    assert result.seed_entropy == MASTER_SEED
    assert result.seed_spawn_key == tuple(seed.spawn_key)
    rebuilt = np.random.SeedSequence(entropy=result.seed_entropy, spawn_key=result.seed_spawn_key)
    assert rebuilt.generate_state(4).tolist() == seed.generate_state(4).tolist()


def test_same_seed_gives_the_same_interval_and_another_seed_a_different_one(small_case):
    def run(master_seed: int, keys: tuple[int, ...]) -> tuple[float, float]:
        result = bootstrap_mean_difference(
            *small_case, master_seed=master_seed, seed_keys=keys, n_resamples=400
        )
        return result.lower, result.upper

    assert run(MASTER_SEED, (1,)) == run(MASTER_SEED, (1,))
    assert run(MASTER_SEED, (1,)) != run(MASTER_SEED, (2,))
    assert run(MASTER_SEED, (1,)) != run(MASTER_SEED, ())
    assert run(MASTER_SEED, (1,)) != run(MASTER_SEED + 1, (1,))


def test_interval_does_not_depend_on_the_row_order(small_case):
    difference, match_ids, competition_ids = small_case
    base = bootstrap_mean_difference(
        difference, match_ids, competition_ids, master_seed=MASTER_SEED, n_resamples=400
    )
    for seed in range(3):
        order = np.random.default_rng(seed).permutation(difference.size)
        shuffled = bootstrap_mean_difference(
            difference[order],
            match_ids[order],
            competition_ids[order],
            master_seed=MASTER_SEED,
            n_resamples=400,
        )
        # The per-match sums add the same numbers in another order, so only rounding differs.
        assert shuffled.mean_difference == pytest.approx(base.mean_difference, abs=1e-13)
        assert shuffled.lower == pytest.approx(base.lower, abs=1e-13)
        assert shuffled.upper == pytest.approx(base.upper, abs=1e-13)


def test_match_totals_are_grouped_by_competition_and_hold_the_per_match_sums(small_case):
    difference, match_ids, competition_ids = small_case
    totals = match_totals(difference, match_ids, competition_ids)
    assert totals.competition_ids.tolist() == [2] * 3 + [7] * 5 + [12] * 4
    assert totals.block_starts.tolist() == [0, 3, 8]
    assert totals.block_sizes.tolist() == [3, 5, 4]
    for start, size in zip(totals.block_starts, totals.block_sizes, strict=True):
        block = totals.match_ids[start : start + size]
        assert block.tolist() == sorted(block.tolist())
    for match, competition, total, count in zip(
        totals.match_ids, totals.competition_ids, totals.sums, totals.counts, strict=True
    ):
        rows = match_ids == match
        assert set(competition_ids[rows].tolist()) == {competition}
        assert count == rows.sum()
        assert total == pytest.approx(difference[rows].sum(), abs=1e-12)


def test_each_resample_keeps_the_number_of_matches_of_each_competition(small_case):
    totals = match_totals(*small_case)
    drawn = draw_match_indices(
        np.random.default_rng(5), totals.block_starts, totals.block_sizes, 2000
    )
    assert drawn.shape == (2000, 12)
    competitions = totals.competition_ids[drawn]
    for competition, size in ((2, 3), (7, 5), (12, 4)):
        assert ((competitions == competition).sum(axis=1) == size).all()
    # With replacement: some resamples repeat a match, and every match is drawn sometimes.
    assert (np.sort(drawn, axis=1)[:, 1:] == np.sort(drawn, axis=1)[:, :-1]).any()
    assert set(np.unique(drawn).tolist()) == set(range(12))


@pytest.mark.parametrize("constant", [0.375, -1.7, 0.1])
def test_constant_difference_gives_a_zero_width_interval_at_the_constant(small_case, constant):
    _, match_ids, competition_ids = small_case
    result = bootstrap_mean_difference(
        np.full(match_ids.size, constant),
        match_ids,
        competition_ids,
        master_seed=MASTER_SEED,
        n_resamples=500,
    )
    assert result.mean_difference == pytest.approx(constant, abs=1e-14)
    assert result.lower == pytest.approx(constant, abs=1e-14)
    assert result.upper == pytest.approx(constant, abs=1e-14)


def test_paired_form_equals_the_difference_form(small_case):
    difference, match_ids, competition_ids = small_case
    reference = np.random.default_rng(8).standard_normal(difference.size)
    model = reference + difference
    np.testing.assert_array_equal(paired_difference(model, reference), model - reference)
    paired = paired_bootstrap(
        model, reference, match_ids, competition_ids, master_seed=MASTER_SEED, n_resamples=300
    )
    direct = bootstrap_mean_difference(
        model - reference, match_ids, competition_ids, master_seed=MASTER_SEED, n_resamples=300
    )
    assert paired == direct
    # "Model minus reference": swapping the two flips the sign and the interval ends.
    swapped = paired_bootstrap(
        reference, model, match_ids, competition_ids, master_seed=MASTER_SEED, n_resamples=300
    )
    assert swapped.mean_difference == pytest.approx(-paired.mean_difference, abs=1e-14)
    assert swapped.lower == pytest.approx(-paired.upper, abs=1e-14)
    assert swapped.upper == pytest.approx(-paired.lower, abs=1e-14)


def test_string_ids_are_accepted(small_case):
    difference, match_ids, competition_ids = small_case
    names = np.array([f"competition-{c:02d}" for c in competition_ids])
    by_int = bootstrap_mean_difference(
        difference, match_ids, competition_ids, master_seed=MASTER_SEED, n_resamples=200
    )
    by_name = bootstrap_mean_difference(
        difference, match_ids, names, master_seed=MASTER_SEED, n_resamples=200
    )
    assert by_name == by_int


def test_interval_covers_the_true_mean_at_about_the_nominal_rate():
    # Match effect sd 0.5 and about 31 passes per match: a pass-level bootstrap would see
    # only about 0.4 of the true standard error and cover near 0.55, so the lower bound
    # also separates the match-cluster bootstrap from that mistake.
    rng = np.random.default_rng(stream(MASTER_SEED, "test_stats_coverage"))
    sizes = {1: 40, 2: 40, 3: 30}
    n_repeats, hits = 1000, 0
    for repeat in range(n_repeats):
        difference, match_ids, competition_ids = make_passes(rng, sizes, mean_passes=30.0)
        result = bootstrap_mean_difference(
            difference,
            match_ids,
            competition_ids,
            master_seed=MASTER_SEED,
            seed_keys=(repeat,),
            n_resamples=1000,
        )
        hits += result.lower <= 0.2 <= result.upper
    coverage = hits / n_repeats
    # Binomial standard error at 0.95 with 1000 repeats is 0.007.
    assert 0.925 <= coverage <= 0.975


def test_full_size_call_is_fast():
    rng = np.random.default_rng(21)
    difference, match_ids, competition_ids = make_passes(
        rng, {2: 57, 7: 56, 11: 57, 12: 60}, mean_passes=800.0
    )
    start = time.perf_counter()
    result = bootstrap_mean_difference(
        difference, match_ids, competition_ids, master_seed=MASTER_SEED
    )
    elapsed = time.perf_counter() - start
    assert result.n_matches == 230
    assert result.n_resamples == 5000
    assert elapsed < 1.0


def test_error_when_lengths_differ(small_case):
    difference, match_ids, competition_ids = small_case
    with pytest.raises(ValueError, match="match_ids has"):
        bootstrap_mean_difference(
            difference, match_ids[:-1], competition_ids, master_seed=MASTER_SEED
        )
    with pytest.raises(ValueError, match="competition_ids has"):
        bootstrap_mean_difference(
            difference, match_ids, competition_ids[:-1], master_seed=MASTER_SEED
        )
    with pytest.raises(ValueError, match="reference_values has"):
        paired_bootstrap(
            difference, difference[:-1], match_ids, competition_ids, master_seed=MASTER_SEED
        )


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_error_on_nan_or_infinite_values(small_case, bad_value):
    difference, match_ids, competition_ids = small_case
    broken = difference.copy()
    broken[5] = bad_value
    with pytest.raises(ValueError, match="NaN or infinite entries, the first at row 5"):
        bootstrap_mean_difference(broken, match_ids, competition_ids, master_seed=MASTER_SEED)
    with pytest.raises(ValueError, match="reference_values has 1 NaN or infinite"):
        paired_bootstrap(difference, broken, match_ids, competition_ids, master_seed=MASTER_SEED)


def test_error_when_a_match_is_in_two_competitions(small_case):
    difference, match_ids, competition_ids = small_case
    broken = competition_ids.copy()
    row = int(np.flatnonzero(competition_ids == 7)[0])
    broken[row] = 2
    with pytest.raises(ValueError, match="more than one competition"):
        bootstrap_mean_difference(difference, match_ids, broken, master_seed=MASTER_SEED)


def test_error_when_a_competition_has_one_match(small_case):
    difference, match_ids, competition_ids = small_case
    first_match = match_ids[competition_ids == 2][0]
    keep = (competition_ids != 2) | (match_ids == first_match)
    with pytest.raises(ValueError, match="competition 2 has one match"):
        bootstrap_mean_difference(
            difference[keep], match_ids[keep], competition_ids[keep], master_seed=MASTER_SEED
        )


def test_error_on_empty_input_wrong_shape_and_bad_settings(small_case):
    difference, match_ids, competition_ids = small_case
    with pytest.raises(ValueError, match="no passes"):
        bootstrap_mean_difference([], [], [], master_seed=MASTER_SEED)
    with pytest.raises(ValueError, match="one-dimensional"):
        bootstrap_mean_difference(
            difference[:, None], match_ids, competition_ids, master_seed=MASTER_SEED
        )
    for n_resamples in (0, -5, 2.5):
        with pytest.raises(ValueError, match="n_resamples"):
            bootstrap_mean_difference(
                difference,
                match_ids,
                competition_ids,
                master_seed=MASTER_SEED,
                n_resamples=n_resamples,
            )
    for level in (0.0, 1.0, 95.0):
        with pytest.raises(ValueError, match="level"):
            bootstrap_mean_difference(
                difference, match_ids, competition_ids, master_seed=MASTER_SEED, level=level
            )
