"""Run with: pytest"""
import numpy as np

from sim import careful_pilot
from stress import confidence_interval, fly, tail_risk


def test_confidence_interval_matches_known_value():
    low, high = confidence_interval(50, 100)
    assert abs(low - 0.404) < 0.001 and abs(high - 0.596) < 0.001


def test_a_perfect_score_is_still_not_certain():
    low, high = confidence_interval(100, 100)
    assert 0.95 < low < 0.97 and high > 0.9999


def test_more_flights_make_the_interval_narrower():
    width = lambda n: np.subtract(*confidence_interval(n // 2, n)[::-1])
    assert width(10_000) < width(100) / 5


def test_tail_risk_averages_only_the_worst_flights():
    assert tail_risk(np.arange(1, 101)) == 98


def test_stronger_wind_makes_landing_harder():
    assert fly(careful_pilot, 1000, 1, wind=6).landed.mean() < fly(careful_pilot, 1000, 1).landed.mean()
