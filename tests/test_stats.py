import numpy as np
import pytest

from stats import cuped, difference, holm, minimum_detectable_effect, sample_ratio_mismatch
from uplift import area_over_random, gain_curve


def test_sample_ratio_flags_a_broken_split():
    assert sample_ratio_mismatch([1000, 1000, 1000]) == pytest.approx(1)
    assert sample_ratio_mismatch([1000, 1000, 1300]) < 0.001


def test_holm_matches_hand_calculation():
    # sorted: .01*3=.03, .03*2=.06, .04*1=.04 -> raised to .06
    assert holm([0.04, 0.01, 0.03]) == pytest.approx([0.06, 0.03, 0.06])


def test_cuped_keeps_the_effect_and_cuts_variance():
    rng = np.random.default_rng(0)
    before = rng.normal(size=20_000)
    treated = rng.integers(0, 2, 20_000).astype(bool)
    y = 2 * before + 0.5 * treated + rng.normal(size=20_000)
    adjusted = cuped(y, before[:, None])
    assert adjusted.var() < 0.3 * y.var()
    assert difference(adjusted[treated], adjusted[~treated])["diff"] == pytest.approx(0.5, abs=0.05)


def test_false_positive_rate_is_about_five_percent():
    rng = np.random.default_rng(0)
    p = [difference(rng.normal(size=200), rng.normal(size=200))["p"] for _ in range(1000)]
    assert 0.03 < np.mean(np.array(p) < 0.05) < 0.07


def test_more_customers_detect_smaller_effects():
    assert minimum_detectable_effect(1, 4000) == pytest.approx(
        minimum_detectable_effect(1, 1000) / 2)


def test_gain_curve_rewards_a_good_score():
    rng = np.random.default_rng(0)
    responsive = rng.integers(0, 2, 40_000)
    treated = rng.integers(0, 2, 40_000).astype(bool)
    y = (rng.random(40_000) < 0.1 + 0.2 * responsive * treated).astype(int)
    assert area_over_random(responsive, y, treated) > 15
    assert abs(area_over_random(rng.random(40_000), y, treated)) < 5
    assert gain_curve(responsive, y, treated)[1][-1] == pytest.approx(100, abs=10)
