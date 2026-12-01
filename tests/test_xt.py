"""The xT surface of SPEC section 7.2 against answers that are worked out by hand."""

import json

import numpy as np
import pandas as pd
import pytest

from cylmix.decision.xt import (
    TABLE_COLUMNS,
    XTSurface,
    fit_xt,
    load_xt,
    surface_table,
    value_iteration,
    xt_figure,
)
from cylmix.pitch import N_ZONES, PITCH_LENGTH, PITCH_WIDTH, ZONES_X, ZONES_Y

A, B, C = 100, 185, 42


def centre(zone: int) -> tuple[float, float]:
    """Centre of a zone in metres (zone = 12 i_x + i_y)."""
    i_x, i_y = divmod(zone, ZONES_Y)
    return (i_x + 0.5) * PITCH_LENGTH / ZONES_X, (i_y + 0.5) * PITCH_WIDTH / ZONES_Y


def action(kind, start, end, success, goal=False) -> dict:
    """One action from the centre of the zone ``start`` to the centre of ``end``."""
    (start_x, start_y), (end_x, end_y) = centre(start), centre(end)
    return {
        "action_type": kind,
        "start_x_m": start_x,
        "start_y_m": start_y,
        "end_x_m": end_x,
        "end_y_m": end_y,
        "success": success,
        "goal": goal,
    }


def moves(start, end, n, success=True, kind="Pass") -> list[dict]:
    return [action(kind, start, end, success) for _ in range(n)]


def shots(start, n, goals) -> list[dict]:
    return [action("Shot", start, start, i < goals, i < goals) for i in range(n)]


def two_zone_actions() -> pd.DataFrame:
    """A: 3 completed moves to B, 1 failed. B: 2 shots (1 goal), 1 move to A, 1 to B."""
    rows = moves(A, B, 3) + moves(A, B, 1, success=False)
    rows += shots(B, 2, 1) + moves(B, A, 1, kind="Carry") + moves(B, B, 1)
    return pd.DataFrame(rows)


def three_zone_actions() -> pd.DataFrame:
    rows = moves(A, B, 5) + moves(A, C, 2) + moves(A, A, 1) + moves(A, B, 2, success=False)
    rows += shots(A, 4, 1)
    rows += moves(B, A, 2, kind="Carry") + moves(B, B, 3) + moves(B, C, 1, success=False)
    rows += shots(B, 6, 3)
    rows += moves(C, A, 4) + moves(C, B, 1) + moves(C, C, 2, success=False)
    return pd.DataFrame(rows)


def test_two_zones_by_hand():
    # s_B = m_B = 1/2, g_B = 1/2, T[B, A] = T[B, B] = 1/2; m_A = 1, T[A, B] = 3/4.
    # xT_A = 3/4 xT_B and xT_B = 1/4 + 1/2 (1/2 xT_A + 1/2 xT_B), so xT_B = 4/9, xT_A = 1/3.
    surface = fit_xt(two_zone_actions(), tolerance=1e-14)
    assert surface.converged
    assert surface.values[B] == pytest.approx(4 / 9, abs=1e-12)
    assert surface.values[A] == pytest.approx(1 / 3, abs=1e-12)
    others = np.delete(surface.values, [A, B])
    assert np.all(others == 0.0)
    assert surface.shot_prob[B] == 0.5
    assert surface.goal_prob[B] == 0.5
    assert surface.move_prob[B] == 0.5
    assert surface.move_prob[A] == 1.0
    assert surface.transition[A, B] == 0.75
    assert surface.transition[B, A] == 0.5
    assert surface.transition[B, B] == 0.5
    assert (surface.n_shots[B], surface.n_goals[B], surface.n_moves[B]) == (2, 1, 2)
    assert (surface.n_shots[A], surface.n_goals[A], surface.n_moves[A]) == (0, 0, 4)
    assert surface.n_dropped == 0


def test_three_zones_against_linear_system():
    # The fixed point solves (I − diag(m) T) xT = s∘g. Counts written out by hand:
    # zone: shots, goals, moves, completed moves to (A, B, C)
    counts = {A: (4, 1, 10, (1, 5, 2)), B: (6, 3, 6, (2, 3, 0)), C: (0, 0, 7, (4, 1, 0))}
    order = [A, B, C]
    s = np.array([counts[z][0] / (counts[z][0] + counts[z][2]) for z in order])
    m = 1.0 - s
    g = np.array([counts[z][1] / counts[z][0] if counts[z][0] else 0.0 for z in order])
    transition = np.array([[n / counts[z][2] for n in counts[z][3]] for z in order])
    expected = np.linalg.solve(np.eye(3) - m[:, None] * transition, s * g)

    surface = fit_xt(three_zone_actions(), tolerance=1e-14)
    assert surface.converged
    np.testing.assert_allclose(surface.values[order], expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(surface.shot_prob[order], s, rtol=0, atol=1e-15)
    np.testing.assert_allclose(surface.goal_prob[order], g, rtol=0, atol=1e-15)
    np.testing.assert_allclose(surface.move_prob[order], m, rtol=0, atol=1e-15)
    np.testing.assert_allclose(
        surface.transition[np.ix_(order, order)], transition, rtol=0, atol=1e-15
    )
    assert np.all(np.delete(surface.values, order) == 0.0)


def test_surface_is_fixed_point_of_the_update():
    surface = fit_xt(three_zone_actions(), tolerance=1e-14)
    update = surface.shot_prob * surface.goal_prob + surface.move_prob * (
        surface.transition @ surface.values
    )
    np.testing.assert_allclose(update, surface.values, rtol=0, atol=1e-13)


def test_stop_rule_is_the_first_small_change():
    actions = three_zone_actions()
    tolerance = 1e-8
    surface = fit_xt(actions, tolerance=tolerance)
    assert surface.converged
    assert surface.max_change < tolerance

    # The same iteration, written out: xT⁰ = 0, stop at the first change below the limit.
    direct = surface.shot_prob * surface.goal_prob
    values = np.zeros(N_ZONES)
    changes = []
    while not changes or changes[-1] >= tolerance:
        updated = direct + surface.move_prob * (surface.transition @ values)
        changes.append(np.abs(updated - values).max())
        values = updated
    assert surface.iterations == len(changes)
    assert surface.max_change == changes[-1]
    assert all(change >= tolerance for change in changes[:-1])
    np.testing.assert_array_equal(surface.values, values)


def test_iteration_limit_clears_the_convergence_flag():
    actions = three_zone_actions()
    surface = fit_xt(actions, max_iterations=3)
    assert not surface.converged
    assert surface.iterations == 3
    assert surface.max_change >= 1e-8
    full = fit_xt(actions)
    assert full.converged
    assert full.iterations > 3
    with pytest.raises(ValueError, match="max_iterations"):
        fit_xt(actions, max_iterations=0)


def test_shots_only_take_two_updates():
    surface = fit_xt(pd.DataFrame(shots(B, 8, 2) + shots(A, 5, 0)))
    # First update: 0 → s∘g. Second update: no change, so it is the first small one.
    assert surface.iterations == 2
    assert surface.max_change == 0.0
    assert surface.converged
    assert surface.values[B] == 0.25
    assert surface.values[A] == 0.0
    assert surface.shot_prob[B] == 1.0
    assert surface.move_prob[B] == 0.0


def test_no_shots_gives_zero_surface_in_one_update():
    surface = fit_xt(pd.DataFrame(moves(A, B, 3) + moves(B, A, 2)))
    assert surface.iterations == 1
    assert surface.converged
    assert np.all(surface.values == 0.0)
    assert np.all(surface.goal_prob == 0.0)


def test_failed_moves_have_value_zero():
    # A only loses the ball on the way to the valuable zone B: its value is 0.
    rows = moves(A, B, 4, success=False) + shots(B, 4, 2)
    # C completes 3 of 4 moves to B: xT_C = 3/4 xT_B, and the row of T sums to 3/4.
    rows += moves(C, B, 3) + moves(C, B, 1, success=False)
    surface = fit_xt(pd.DataFrame(rows))
    assert surface.values[B] == 0.5
    assert surface.values[A] == 0.0
    assert surface.move_prob[A] == 1.0
    assert surface.transition[A].sum() == 0.0
    assert surface.transition[C].sum() == 0.75
    assert surface.values[C] == pytest.approx(0.375, abs=1e-15)


def test_zone_without_shots_gets_its_value_from_moves():
    surface = fit_xt(two_zone_actions(), tolerance=1e-14)
    assert surface.n_shots[A] == 0
    assert surface.shot_prob[A] == 0.0
    assert surface.goal_prob[A] == 0.0
    assert surface.values[A] == pytest.approx(0.75 * surface.values[B], abs=1e-14)
    # A zone with no action at all has no value and an empty row.
    assert surface.values[C] == 0.0
    assert surface.move_prob[C] == 0.0
    assert surface.transition[C].sum() == 0.0


def test_values_and_probabilities_stay_in_range_on_random_actions():
    rng = np.random.default_rng(7)
    n = 20_000
    kind = rng.choice(["Pass", "Carry", "Shot"], size=n, p=[0.55, 0.4, 0.05])
    success = rng.random(n) < 0.7
    is_shot = kind == "Shot"
    actions = pd.DataFrame(
        {
            "action_type": kind,
            "start_x_m": rng.uniform(0, PITCH_LENGTH, n),
            "start_y_m": rng.uniform(0, PITCH_WIDTH, n),
            "end_x_m": rng.uniform(0, PITCH_LENGTH, n),
            "end_y_m": rng.uniform(0, PITCH_WIDTH, n),
            "success": np.where(is_shot, rng.random(n) < 0.3, success),
            "goal": False,
        }
    )
    actions["goal"] = actions["success"] & is_shot
    surface = fit_xt(actions)
    assert surface.converged
    assert surface.n_dropped == 0
    assert surface.values.min() >= 0.0
    assert surface.values.max() <= 1.0
    for name in ("shot_prob", "goal_prob", "move_prob"):
        vector = getattr(surface, name)
        assert vector.min() >= 0.0
        assert vector.max() <= 1.0
    seen = (surface.n_shots + surface.n_moves) > 0
    np.testing.assert_allclose((surface.shot_prob + surface.move_prob)[seen], 1.0, atol=1e-15)
    row_sums = surface.transition.sum(axis=1)
    assert row_sums.max() <= 1.0 + 1e-12
    assert surface.transition.min() >= 0.0
    assert surface.n_shots.sum() + surface.n_moves.sum() == n
    assert surface.n_goals.sum() == int(actions["goal"].sum())
    # A zone can not be worth more than the best goal rate of a shot.
    assert surface.values.max() <= surface.goal_prob.max() + 1e-12


def test_off_pitch_actions_are_dropped_and_counted():
    base = two_zone_actions()
    extra = pd.DataFrame(
        [
            {**action("Pass", A, B, True), "end_x_m": PITCH_LENGTH + 0.5},
            {**action("Carry", A, B, True), "start_y_m": -0.1},
            {**action("Pass", A, B, False), "end_y_m": np.nan},
            {**action("Shot", B, B, True, True), "start_x_m": PITCH_LENGTH + 1.0},
        ]
    )
    # The end of a shot is not a zone of the surface: this shot stays.
    kept_shot = pd.DataFrame([{**action("Shot", B, B, False), "end_x_m": PITCH_LENGTH + 2.0}])
    surface = fit_xt(pd.concat([base, extra], ignore_index=True), tolerance=1e-14)
    reference = fit_xt(base, tolerance=1e-14)
    assert surface.n_dropped == 4
    np.testing.assert_array_equal(surface.values, reference.values)
    np.testing.assert_array_equal(surface.n_moves, reference.n_moves)
    np.testing.assert_array_equal(surface.n_shots, reference.n_shots)

    with_shot = fit_xt(pd.concat([base, kept_shot], ignore_index=True))
    assert with_shot.n_dropped == 0
    assert with_shot.n_shots[B] == reference.n_shots[B] + 1


def test_far_border_belongs_to_the_last_zone():
    corner = {
        **action("Shot", 0, 0, True, True),
        "start_x_m": PITCH_LENGTH,
        "start_y_m": PITCH_WIDTH,
    }
    surface = fit_xt(pd.DataFrame([corner]))
    assert surface.n_dropped == 0
    assert surface.n_shots[N_ZONES - 1] == 1
    assert surface.values[N_ZONES - 1] == 1.0


def test_grid_is_indexed_by_i_x_then_i_y():
    surface = fit_xt(three_zone_actions())
    grid = surface.grid()
    assert grid.shape == (ZONES_X, ZONES_Y)
    for zone in (A, B, C):
        i_x, i_y = divmod(zone, ZONES_Y)
        assert grid[i_x, i_y] == surface.values[zone]


def test_json_round_trip(tmp_path):
    surface = fit_xt(three_zone_actions())
    text = surface.to_json({"master_seed": 1, "note": "test"})
    assert json.loads(text)["provenance"] == {"master_seed": 1, "note": "test"}
    assert "provenance" not in json.loads(surface.to_json())
    file = tmp_path / "xt_surface.json"
    file.write_text(text)
    for loaded in (XTSurface.from_json(text), load_xt(file)):
        for name in ("values", "shot_prob", "goal_prob", "move_prob", "transition"):
            np.testing.assert_array_equal(getattr(loaded, name), getattr(surface, name))
        for name in ("n_shots", "n_moves", "n_goals"):
            np.testing.assert_array_equal(getattr(loaded, name), getattr(surface, name))
            assert getattr(loaded, name).dtype == np.int64
        assert loaded.iterations == surface.iterations
        assert loaded.max_change == surface.max_change
        assert loaded.converged is surface.converged
        assert loaded.n_dropped == surface.n_dropped
    with pytest.raises(ValueError, match="xT surface"):
        XTSurface.from_json(json.dumps({"kind": "other"}))


def test_bad_input_raises():
    actions = two_zone_actions()
    with pytest.raises(ValueError, match="unknown action types"):
        fit_xt(pd.concat([actions, pd.DataFrame([action("Clearance", A, B, True)])]))
    with pytest.raises(ValueError, match="no column"):
        fit_xt(actions.drop(columns="goal"))


def test_value_iteration_alone():
    # One zone that shoots half of the time (goal rate 0.2) and keeps the ball otherwise
    # with success 0.5: xT = 0.1 + 0.25 xT, so xT = 2/15.
    values, iterations, change, converged = value_iteration(
        np.array([0.5]), np.array([0.2]), np.array([0.5]), np.array([[0.5]]), tolerance=1e-15
    )
    assert converged
    assert change < 1e-15
    assert iterations > 2
    assert values[0] == pytest.approx(2 / 15, abs=1e-14)


def test_surface_table():
    surface = fit_xt(three_zone_actions())
    table = surface_table(surface)
    assert list(table.columns) == TABLE_COLUMNS
    assert len(table) == N_ZONES
    np.testing.assert_array_equal(table["zone"], ZONES_Y * table["i_x"] + table["i_y"])
    np.testing.assert_array_equal(table["xT"], surface.values)
    row = table.set_index("zone").loc[A]
    assert (row["n_shots"], row["n_goals"], row["n_moves"]) == (4, 1, 10)
    assert row["move_success_rate"] == pytest.approx(0.8)


def test_figure_files(tmp_path):
    files = xt_figure(fit_xt(three_zone_actions()), tmp_path / "figures" / "xt", title="test")
    assert [file.suffix for file in files] == [".pdf", ".png"]
    assert all(file.stat().st_size > 0 for file in files)
