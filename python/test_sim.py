"""Run with: pytest"""
import numpy as np
import pytest

from sim import Rockets, careful_pilot, fly, late_pilot, tuned_pilot


class NoWind:
    """Stands in for the random generator so gusts are exactly zero."""

    def random(self, n):
        return np.full(n, 0.5)


# Where the JavaScript version ends up after 8 seconds from the same start:
# x, y, vx, vy, tilt, fuel
JS_LATE = [21.1268, 310.4131, -3.0733, -59.5192, 0.0247, 35.035]
JS_CAREFUL = [24.7929, 342.2778, -3.9584, -48.1234, 0.0339, 34.2342]


@pytest.mark.parametrize("pilot, dead, when, expected", [
    (late_pilot, 2, 4, JS_LATE),
    (careful_pilot, 0, 3, JS_CAREFUL),
])
def test_matches_the_javascript_version(pilot, dead, when, expected):
    r = Rockets(1, failures=0)
    r.x[:], r.vx[:], r.vy[:], r.tilt[:], r.breeze[:] = 60, -3, -78, 0.05, 0.4
    r.dies_at[0, dead] = when
    r.rng = NoWind()
    for _ in range(480):
        r.step(*pilot(r))
    got = [r.x[0], r.y[0], r.vx[0], r.vy[0], r.tilt[0], r.fuel[0]]
    assert got == pytest.approx(expected, abs=1e-3)


def test_with_engines_off_every_rocket_crashes():
    off = lambda r: (np.zeros(r.n), np.zeros(r.n))
    assert fly(off, 100)["landed"] == 0


def test_the_right_number_of_engines_die():
    for failures in range(3):
        r = Rockets(500, failures)
        r.t = 60
        assert (r.working().sum(axis=1) == 3 - failures).all()


def test_no_fuel_burns_after_touchdown():
    r = Rockets(50, failures=0, seed=1)
    while r.flying.any():
        r.step(*late_pilot(r))
    before = r.fuel.copy()
    r.step(np.ones(50), np.zeros(50))
    assert (r.fuel == before).all()


def test_same_seed_gives_same_result():
    assert fly(late_pilot, 200, 2, seed=7) == fly(late_pilot, 200, 2, seed=7)


def test_careful_pilot_survives_losing_two_engines():
    assert fly(careful_pilot, 1000, 2, seed=0)["landed"] > 0.95


def test_tuning_saves_fuel_without_losing_landings():
    before, after = fly(careful_pilot, 2000, 2, seed=0), fly(tuned_pilot, 2000, 2, seed=0)
    assert after["fuel_used"] < before["fuel_used"] - 0.02
    assert after["landed"] > 0.98
