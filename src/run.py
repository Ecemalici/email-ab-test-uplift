"""Run the whole analysis and save the results.   python src/run.py"""
import json

import numpy as np
from scipy import stats as st

from data import ROOT, features, load
from plots import plot_effects, plot_uplift
from stats import cuped, difference, holm, minimum_detectable_effect, sample_ratio_mismatch
from uplift import area_over_random, bootstrap_area, cross_fitted_uplift, gain_curve

METRICS = ["visit", "conversion", "spend"]


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(v) for v in value]
    return float(f"{value:.6g}") if isinstance(value, (float, np.floating)) else value


def main():
    df = load()
    x = features(df)
    arm = {name: (df.arm == name).to_numpy() for name in ["control", "mens", "womens"]}
    out = {"customers": len(df), "arm_sizes": {k: int(v.sum()) for k, v in arm.items()}}

    # 1. Can the experiment be trusted?
    balance = {c: st.f_oneway(*[x[c][m] for m in arm.values()]).pvalue for c in x}
    out["checks"] = {
        "sample_ratio_p": sample_ratio_mismatch(list(out["arm_sizes"].values())),
        "balance_p": balance,
        "balance_min_p_holm": holm(list(balance.values())).min(),
    }

    # 2. Did the emails work? Six comparisons, so p-values are Holm-adjusted.
    effects = {
        f"{name}_{metric}": difference(df[metric][arm[name]], df[metric][arm["control"]])
        for name in ["mens", "womens"] for metric in METRICS
    }
    for key, p in zip(effects, holm([e["p"] for e in effects.values()])):
        effects[key]["p_holm"] = p
    out["effects"] = effects
    out["mens_vs_womens"] = {
        m: difference(df[m][arm["mens"]], df[m][arm["womens"]]) for m in METRICS}

    # 3. Does adjusting for past behaviour sharpen the answer?
    out["variance_removed_by_cuped"] = {
        m: 1 - cuped(df[m], x).var() / df[m].var(ddof=0) for m in METRICS}
    n = min(out["arm_sizes"].values())
    out["minimum_detectable_effect"] = {
        m: minimum_detectable_effect(df[m][arm["control"]].std(), n) for m in METRICS}

    # 4. Who should get which email?
    out["uplift"], curves = {}, {}
    for name in ["mens", "womens"]:
        rows = arm[name] | arm["control"]
        treated, y = arm[name][rows], df.visit[rows].to_numpy()
        score = cross_fitted_uplift(x[rows], y, treated)
        shares, gains = gain_curve(score, y, treated)
        half = len(shares) // 2
        bought_womens = df.womens[rows].to_numpy()
        out["uplift"][name] = {
            "area_over_random": area_over_random(score, y, treated),
            "area_ci": bootstrap_area(score, y, treated),
            "share_of_gain_from_top_half": gains[half] / gains[-1],
            "effect_bought_womens": difference(
                y[treated & (bought_womens == 1)], y[~treated & (bought_womens == 1)]),
            "effect_not_bought_womens": difference(
                y[treated & (bought_womens == 0)], y[~treated & (bought_womens == 0)]),
        }
        curves[name] = (shares, gains)

    out = clean(out)
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(out, indent=2))
    plot_effects(out, ROOT / "reports" / "effects.png")
    plot_uplift(curves, ROOT / "reports" / "uplift.png")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
