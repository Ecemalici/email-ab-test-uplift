"""Who should get the email? A T-learner, judged only on customers it never saw."""
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedKFold

PARAMS = dict(
    n_estimators=120, learning_rate=0.04, num_leaves=8, min_child_samples=200,
    subsample=0.8, subsample_freq=1, random_state=0, n_jobs=2, verbose=-1,
)


def cross_fitted_uplift(x, y, treated, folds: int = 5, seed: int = 0) -> np.ndarray:
    """Predicted change in visit probability; every row is scored out of fold."""
    x, y, treated = np.asarray(x), np.asarray(y), np.asarray(treated).astype(bool)
    uplift = np.zeros(len(y))
    split = StratifiedKFold(folds, shuffle=True, random_state=seed)
    for train, test in split.split(x, treated * 2 + y):
        with_email = LGBMClassifier(**PARAMS).fit(x[train][treated[train]], y[train][treated[train]])
        without = LGBMClassifier(**PARAMS).fit(x[train][~treated[train]], y[train][~treated[train]])
        uplift[test] = (
            with_email.predict_proba(x[test])[:, 1] - without.predict_proba(x[test])[:, 1]
        )
    return uplift


def gain_curve(score, y, treated, points: int = 20):
    """Extra visits per 1,000 customers when emailing the top share by score.

    Each point is share x (treated mean - control mean) among those selected.
    """
    order = np.argsort(-np.asarray(score), kind="stable")
    y, treated = np.asarray(y, float)[order], np.asarray(treated).astype(bool)[order]
    shares = np.linspace(0, 1, points + 1)
    gains = [0.0]
    for share in shares[1:]:
        n = round(share * len(y))
        gains.append(1000 * share * (y[:n][treated[:n]].mean() - y[:n][~treated[:n]].mean()))
    return shares, np.array(gains)


def area_over_random(score, y, treated) -> float:
    """Mean gain above the straight line that random targeting would give."""
    shares, gains = gain_curve(score, y, treated)
    return float((gains - shares * gains[-1]).mean())


def bootstrap_area(score, y, treated, n_boot: int = 500, seed: int = 0):
    rng = np.random.default_rng(seed)
    score, y, treated = map(np.asarray, (score, y, treated))
    draws = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        draws.append(area_over_random(score[i], y[i], treated[i]))
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(low), float(high)
