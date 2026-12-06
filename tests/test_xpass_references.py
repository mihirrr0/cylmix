"""Reference classifiers of the completion forecast: columns, tuning, leakage guards."""

from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from cylmix.decision import xpass_metrics
from cylmix.decision import xpass_references as references

FULL = ("s_x", "s_y", "ell", "cos_theta", "sin_theta")
PREPASS = ("s_x", "s_y", "cos_theta", "sin_theta")
BOOSTING = {
    "learning_rates": [0.05, 0.1],
    "max_leaf_nodes": [15, 31, 63],
    "max_iter": 2000,
    "n_iter_no_change": 20,
    "random_state": 7,
}
LOGISTIC = {"grid": [0.01, 0.1, 1.0, 10.0, 100.0], "max_iter": 2000, "tol": 1e-8}


def passes(seed, n):
    """Passes whose completion depends on the start, the length and the direction."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "event_id": [f"e{seed}-{i}" for i in range(n)],
            "s_x": rng.uniform(0, 105, n),
            "s_y": rng.uniform(0, 68, n),
            "ell": rng.normal(2.6, 0.6, n),
            "theta": rng.uniform(-np.pi, np.pi, n),
        }
    )
    logit = 2.5 - 0.9 * (frame["ell"] - 2.6) - 0.8 * np.cos(frame["theta"]) - 0.01 * frame["s_x"]
    frame["completed"] = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(np.int8)
    return frame


@pytest.fixture(scope="module")
def data():
    return passes(1, 3000), passes(2, 1200)


def inputs(frame, input):
    return frame[["event_id", "completed", *references.PASS_COLUMNS[input]]]


# ----- columns -------------------------------------------------------------------------


def test_columns_of_the_three_inputs():
    assert references.PASS_COLUMNS == {
        "full": ("s_x", "s_y", "ell", "theta"),
        "prepass": ("s_x", "s_y", "theta"),
        "start": ("s_x", "s_y"),
    }
    assert references.RAW_INPUTS == {"full": FULL, "prepass": PREPASS, "start": ("s_x", "s_y")}


def test_raw_inputs_of_the_full_and_the_pre_pass_input(data):
    train, _ = data
    full = references.raw_inputs(inputs(train, "full"), "full")
    assert tuple(full.columns) == FULL
    assert np.array_equal(full["ell"], train["ell"])
    assert np.array_equal(full["cos_theta"], np.cos(train["theta"]))
    assert np.array_equal(full["sin_theta"], np.sin(train["theta"]))
    prepass = references.raw_inputs(inputs(train, "prepass"), "prepass")
    assert tuple(prepass.columns) == PREPASS
    assert np.array_equal(prepass["s_x"], train["s_x"])


@pytest.mark.parametrize(
    "column", ["ell", "r", "e_x", "e_y", "sb_end_x", "sb_end_y", "sb_length", "outcome", "height"]
)
def test_the_pre_pass_input_refuses_a_table_with_a_length_or_end_column(data, column):
    train, _ = data
    frame = inputs(train, "prepass").assign(**{column: 1.0})
    with pytest.raises(ValueError, match="may not see"):
        references.raw_inputs(frame, "prepass")


@pytest.mark.parametrize("column", ["outcome", "height", "body_part", "under_pressure", "e_x"])
def test_the_full_input_refuses_every_column_that_is_no_model_column(data, column):
    train, _ = data
    with pytest.raises(ValueError, match="may not see"):
        references.raw_inputs(inputs(train, "full").assign(**{column: 1.0}), "full")
    with pytest.raises(ValueError, match="needs the columns"):
        references.raw_inputs(inputs(train, "prepass"), "full")
    with pytest.raises(ValueError, match="unknown input"):
        references.raw_inputs(inputs(train, "full"), "other")


def test_design_matrix_has_the_raw_inputs_and_every_pairwise_product(data):
    train, _ = data
    for input, raw_names, n_columns in (
        ("full", FULL, 15),
        ("prepass", PREPASS, 10),
        ("start", ("s_x", "s_y"), 3),
    ):
        raw = references.raw_inputs(inputs(train, input), input)
        design = references.design_matrix(raw)
        products = [f"{a}*{b}" for a, b in combinations(raw_names, 2)]
        assert list(design.columns) == [*raw_names, *products] and design.shape[1] == n_columns
        assert list(design.columns) == references.design_columns(raw_names)
        for a, b in combinations(raw_names, 2):
            assert np.array_equal(design[f"{a}*{b}"], raw[a] * raw[b])
        # No square of a raw input and no column of the length in the start + direction design.
        assert not any(name == f"{a}*{a}" for name in design.columns for a in raw_names)
        if input in ("prepass", "start"):
            assert not any("ell" in name for name in design.columns)
        if input == "start":
            assert list(design.columns) == ["s_x", "s_y", "s_x*s_y"]


def test_standardizer_uses_the_training_mean_and_sd(data):
    train, val = data
    design = references.design_matrix(references.raw_inputs(inputs(train, "full"), "full"))
    standardizer = references.Standardizer.fit(design)
    assert standardizer.mean == pytest.approx(design.to_numpy().mean(axis=0))
    assert standardizer.sd == pytest.approx(design.to_numpy().std(axis=0))
    scaled = standardizer.transform(design).to_numpy()
    assert scaled.mean(axis=0) == pytest.approx(0.0, abs=1e-12)
    assert scaled.std(axis=0) == pytest.approx(1.0, abs=1e-12)
    # The validation passes are scaled with the numbers of the training passes.
    other = references.design_matrix(references.raw_inputs(inputs(val, "full"), "full"))
    expected = (other.to_numpy() - design.to_numpy().mean(axis=0)) / design.to_numpy().std(axis=0)
    assert standardizer.transform(other).to_numpy() == pytest.approx(expected)
    with pytest.raises(ValueError, match="columns"):
        standardizer.transform(other.iloc[:, ::-1])
    with pytest.raises(ValueError, match="constant"):
        references.Standardizer.fit(design.assign(s_x=1.0))


# ----- logistic regression -------------------------------------------------------------


@pytest.fixture(scope="module")
def logistic(data):
    train, val = data
    out = {}
    for input in ("full", "prepass", "start"):
        out[input] = references.fit_logistic(
            references.raw_inputs(inputs(train, input), input),
            train["completed"].to_numpy(),
            references.raw_inputs(inputs(val, input), input),
            val["completed"].to_numpy(),
            input=input,
            **LOGISTIC,
        )
    return out


def test_logistic_has_15_10_and_3_standardized_columns(logistic):
    for input, raw_names, n_columns in (
        ("full", FULL, 15),
        ("prepass", PREPASS, 10),
        ("start", ("s_x", "s_y"), 3),
    ):
        reference, record = logistic[input]
        assert record["n_features"] == n_columns and len(record["features"]) == n_columns
        assert record["raw_inputs"] == list(raw_names)
        assert reference.raw_columns == raw_names
        assert list(reference.estimator.feature_names_in_) == record["features"]
        assert reference.estimator.coef_.shape == (1, n_columns)
        assert len(record["standardization"]["mean"]) == n_columns
    assert not any("ell" in name for name in logistic["prepass"][1]["features"])


def test_logistic_grid_is_chosen_by_the_validation_log_loss(logistic, data):
    _, val = data
    reference, record = logistic["full"]
    assert [cell["C"] for cell in record["grid"]] == LOGISTIC["grid"]
    losses = [cell["validation_log_loss"] for cell in record["grid"]]
    assert record["chosen"] == record["grid"][int(np.argmin(losses))]
    assert all(cell["converged"] for cell in record["grid"])
    # The saved estimator is the chosen cell, and its loss is the one of the record.
    assert record["chosen"]["C"] == reference.estimator.C
    probability = reference.predict(references.raw_inputs(inputs(val, "full"), "full"))
    clipped, _ = xpass_metrics.clip_probability(probability)
    loss = xpass_metrics.log_loss(clipped, val["completed"].to_numpy())
    assert loss == pytest.approx(record["chosen"]["validation_log_loss"], rel=1e-12)
    # The length helps on these passes: the full input beats the start + direction input.
    assert loss < logistic["prepass"][1]["chosen"]["validation_log_loss"]


def test_logistic_prediction_is_the_formula_on_the_standardized_columns(logistic, data):
    _, val = data
    reference, _ = logistic["prepass"]
    raw = references.raw_inputs(inputs(val, "prepass"), "prepass")
    design = references.design_matrix(raw).to_numpy()
    scaled = (design - reference.standardizer.mean) / reference.standardizer.sd
    logit = scaled @ reference.estimator.coef_[0] + reference.estimator.intercept_[0]
    assert reference.predict(raw) == pytest.approx(1 / (1 + np.exp(-logit)), rel=1e-10)


# ----- boosting ------------------------------------------------------------------------


@pytest.fixture(scope="module")
def boosting(data):
    train, val = data
    out = {}
    for input in ("full", "prepass"):
        out[input] = references.fit_boosting(
            references.raw_inputs(inputs(train, input), input),
            train["completed"].to_numpy(),
            references.raw_inputs(inputs(val, input), input),
            val["completed"].to_numpy(),
            input=input,
            **BOOSTING,
        )
    return out


def test_boosting_uses_the_raw_inputs_and_the_grid_of_the_spec(boosting):
    for input, raw_names in (("full", FULL), ("prepass", PREPASS)):
        reference, record = boosting[input]
        assert record["features"] == list(raw_names) and record["n_features"] == len(raw_names)
        assert list(reference.estimator.feature_names_in_) == list(raw_names)
        assert reference.standardizer is None
        cells = [(cell["learning_rate"], cell["max_leaf_nodes"]) for cell in record["grid"]]
        assert cells == [(rate, leaves) for rate in (0.05, 0.1) for leaves in (15, 31, 63)]
        losses = [cell["validation_log_loss"] for cell in record["grid"]]
        assert record["chosen"] == record["grid"][int(np.argmin(losses))]
        estimator = reference.estimator
        assert estimator.max_iter == 2000 and estimator.n_iter_no_change == 20
        assert estimator.early_stopping is True and estimator.scoring == "loss"
        assert estimator.loss == "log_loss"
        assert estimator.learning_rate == record["chosen"]["learning_rate"]
        assert estimator.max_leaf_nodes == record["chosen"]["max_leaf_nodes"]
        assert record["iterations"] == estimator.n_iter_ < 2000
        assert all(cell["stopped_early"] for cell in record["grid"])


def test_boosting_stops_on_the_validation_passes(boosting, data):
    train, val = data
    reference, record = boosting["full"]
    estimator = reference.estimator
    # scikit-learn holds one validation score per iteration and one for the start.
    assert len(estimator.validation_score_) == estimator.n_iter_ + 1
    # The last score is the loss of the fitted model on the validation passes we gave.
    probability = reference.predict(references.raw_inputs(inputs(val, "full"), "full"))
    clipped, _ = xpass_metrics.clip_probability(probability)
    loss = xpass_metrics.log_loss(clipped, val["completed"].to_numpy())
    assert loss == pytest.approx(-estimator.validation_score_[-1], rel=1e-9)
    assert loss == pytest.approx(record["chosen"]["validation_log_loss"], rel=1e-12)
    # 20 iterations without a gain: the best score is 20 iterations before the end.
    best = int(np.argmax(estimator.validation_score_))
    assert estimator.n_iter_ - best == 20


def test_tuning_depends_on_the_validation_passes_only(data):
    train, val = data
    arguments = {"input": "prepass", **BOOSTING}
    raw_train = references.raw_inputs(inputs(train, "prepass"), "prepass")
    y_train = train["completed"].to_numpy()

    def fit(frame):
        raw_val = references.raw_inputs(inputs(frame, "prepass"), "prepass")
        return references.fit_boosting(
            raw_train, y_train, raw_val, frame["completed"].to_numpy(), **arguments
        )[1]

    first, again, other = fit(val), fit(val), fit(passes(3, 1200))
    drop = ("seconds",)
    strip = [
        [{k: v for k, v in cell.items() if k not in drop} for cell in r["grid"]]
        for r in (first, again, other)
    ]
    # The same passes give the same grid; other validation passes give another one.
    assert strip[0] == strip[1]
    assert strip[0] != strip[2]


def test_fits_are_reproducible(logistic, boosting, data):
    train, val = data
    raw_train = references.raw_inputs(inputs(train, "full"), "full")
    raw_val = references.raw_inputs(inputs(val, "full"), "full")
    y_train, y_val = train["completed"].to_numpy(), val["completed"].to_numpy()
    again, _ = references.fit_boosting(raw_train, y_train, raw_val, y_val, input="full", **BOOSTING)
    assert np.array_equal(again.predict(raw_val), boosting["full"][0].predict(raw_val))
    again, _ = references.fit_logistic(raw_train, y_train, raw_val, y_val, input="full", **LOGISTIC)
    assert np.array_equal(again.predict(raw_val), logistic["full"][0].predict(raw_val))


# ----- leakage guards of a fitted reference --------------------------------------------


@pytest.mark.parametrize("name", ["logistic", "boosting"])
def test_a_pre_pass_reference_cannot_receive_the_length(name, logistic, boosting, data):
    _, val = data
    reference = {"logistic": logistic, "boosting": boosting}[name]["prepass"][0]
    assert "ell" not in reference.raw_columns
    assert not any("ell" in column for column in reference.estimator.feature_names_in_)
    full = references.raw_inputs(inputs(val, "full"), "full")
    with pytest.raises(ValueError, match="takes the columns"):
        reference.predict(full)
    # Four columns with the length under another position are refused by name.
    swapped = full[["s_x", "s_y", "ell", "sin_theta"]]
    with pytest.raises(ValueError, match="takes the columns"):
        reference.predict(swapped)
    # The estimator itself refuses other column names, too.
    renamed = swapped.rename(columns={"ell": "cos_theta"})[list(PREPASS)].rename(
        columns={"cos_theta": "ell"}
    )
    with pytest.raises(ValueError, match="feature names"):
        reference.estimator.predict_proba(renamed)


def test_labels_must_be_binary_with_both_classes(data):
    train, val = data
    raw_train = references.raw_inputs(inputs(train, "prepass"), "prepass")
    raw_val = references.raw_inputs(inputs(val, "prepass"), "prepass")
    with pytest.raises(ValueError, match="0 and 1"):
        references.fit_logistic(
            raw_train, np.ones(len(train)), raw_val, val["completed"], input="prepass", **LOGISTIC
        )


# ----- files ---------------------------------------------------------------------------


def test_save_and_load_keep_the_forecast_and_check_the_hash(tmp_path, boosting, data):
    _, val = data
    reference, _ = boosting["prepass"]
    file = tmp_path / "references" / "boosting__prepass.joblib"
    sha256 = references.save_reference(reference, file)
    loaded = references.load_reference(file, sha256)
    raw = references.raw_inputs(inputs(val, "prepass"), "prepass")
    assert np.array_equal(loaded.predict(raw), reference.predict(raw))
    assert loaded.raw_columns == PREPASS and loaded.input == "prepass"
    with pytest.raises(ValueError, match="not the file"):
        references.load_reference(file, "0" * 64)
