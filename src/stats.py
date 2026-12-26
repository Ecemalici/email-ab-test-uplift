"""The statistics behind the A/B test, written out so each step can be checked."""
import numpy as np
from scipy import stats


def sample_ratio_mismatch(counts) -> float:
    """p-value that the arms were filled in the planned equal split."""
    return float(stats.chisquare(counts).pvalue)


def difference(treated, control, alpha: float = 0.05) -> dict:
    """Difference in means with a Welch interval. Works for rates and for revenue."""
    t, c = np.asarray(treated, float), np.asarray(control, float)
    result = stats.ttest_ind(t, c, equal_var=False)
    ci = result.confidence_interval(1 - alpha)
    diff = t.mean() - c.mean()
    return {
        "baseline": c.mean(), "treated": t.mean(), "diff": diff,
        "relative": diff / c.mean(), "low": ci.low, "high": ci.high,
        "p": float(result.pvalue),
    }


def holm(p_values) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(p_values, float)
    order = np.argsort(p)
    scaled = p[order] * (len(p) - np.arange(len(p)))
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(np.maximum.accumulate(scaled), 1)
    return adjusted


def cuped(y, covariates) -> np.ndarray:
    """Remove the part of y explained by pre-experiment covariates.

    The coefficients are pooled across arms. Randomisation makes the covariates
    independent of the arm, so the treatment effect is not biased.
    """
    y = np.asarray(y, float)
    x = np.asarray(covariates, float)
    x = x - x.mean(axis=0)
    theta, *_ = np.linalg.lstsq(x, y - y.mean(), rcond=None)
    return y - x @ theta


def minimum_detectable_effect(sd, n_per_arm, alpha=0.05, power=0.8) -> float:
    """Smallest true difference this test would detect `power` of the time."""
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return float(z * sd * np.sqrt(2 / n_per_arm))
