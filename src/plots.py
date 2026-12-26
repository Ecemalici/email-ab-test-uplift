import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GREY, INK, MUTED = "#257de0", "#f47230", "#b9b8b2", "#191919", "#666666"
COLORS = {"mens": BLUE, "womens": ORANGE}
LABELS = {"mens": "Men's email", "womens": "Women's email"}
plt.rcParams.update({
    "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": GREY,
    "savefig.dpi": 160, "savefig.bbox": "tight",
})


def plot_effects(out, path):
    panels = [("visit", "Visit rate", 100, "{:+.1f} pts"),
              ("conversion", "Conversion rate", 100, "{:+.2f} pts"),
              ("spend", "Revenue per customer", 1, "{:+.2f} USD")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 2.6), sharey=True, layout="constrained")
    for ax, (metric, title, scale, text) in zip(axes, panels):
        for y, arm in enumerate(["womens", "mens"]):
            e = out["effects"][f"{arm}_{metric}"]
            ax.plot([e["low"] * scale, e["high"] * scale], [y, y], color=COLORS[arm], lw=2)
            ax.plot(e["diff"] * scale, y, "o", ms=9, color=COLORS[arm])
            ax.annotate(text.format(e["diff"] * scale), (e["diff"] * scale, y),
                        xytext=(0, 10), textcoords="offset points", ha="center")
        ax.axvline(0, color=GREY, lw=1)
        ax.set_ylim(-0.5, 1.6)
        ax.set_xlim(left=0 - ax.get_xlim()[1] * 0.04)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_yticks([0, 1], [LABELS["womens"], LABELS["mens"]])
        ax.set_title(title, loc="left", fontsize=12)
        ax.set_xlabel("Change vs no email (95% interval)")
    fig.savefig(path)
    plt.close(fig)


def plot_uplift(curves, path):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True, layout="constrained")
    for ax, (arm, (shares, gains)) in zip(axes, curves.items()):
        ax.plot(shares * 100, shares * gains[-1], "--", color=MUTED, lw=1.5, label="Random order")
        ax.plot(shares * 100, gains, color=COLORS[arm], lw=2, label="Ranked by the model")
        ax.set_title(LABELS[arm], loc="left", fontsize=12)
        ax.set_xlabel("Share of customers emailed (%)")
        ax.grid(axis="y", color="#ecebe6")
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="upper left")
    axes[0].set_ylabel("Extra visits per 1,000 customers")
    fig.savefig(path)
    plt.close(fig)
