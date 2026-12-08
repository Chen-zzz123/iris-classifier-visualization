"""Figure 1 of the report: one model seen at three stages.

Rendered at the size it is printed at (about 15.7 cm wide), so the labels come
out at their true 7 pt instead of being scaled down to nothing. Panel titles
and repeated axis labels were deliberately dropped: the caption says what the
three panels are, and only the left panel needs a y axis.

    python make_concept.py        ->  figs/concept_stages.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BLUE, ORANGE, GREEN = "#3B6EA5", "#DE8A3B", "#4E9A51"
INK, MUTED = "#25292F", "#6B7280"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.0,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelsize": 6.4, "ytick.labelsize": 6.4,
})

XLIM, YLIM = (0.6, 7.3), (-0.1, 2.8)


def build():
    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target
    tr, _ = train_test_split(np.arange(len(y)), test_size=0.3,
                             stratify=y, random_state=42)
    sc = StandardScaler().fit(X[tr])
    model = LogisticRegression(max_iter=500).fit(sc.transform(X[tr]), y[tr])
    xx, yy = np.meshgrid(np.linspace(*XLIM, 320), np.linspace(*YLIM, 240))
    region = model.predict(sc.transform(np.c_[xx.ravel(), yy.ravel()]))
    return X, y, model, sc, xx, yy, region.reshape(xx.shape)


def frame(ax, ylabel=False, xlabel=False):
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_xticks([1, 2, 3, 4, 5, 6, 7])
    ax.set_yticks([0, 0.5, 1.0, 1.5, 2.0, 2.5])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(0.7)
    ax.tick_params(length=2, width=0.6, pad=1.6)
    if ylabel:
        ax.set_ylabel("petal width $x_4$ (cm)", fontsize=7)
    else:
        ax.set_yticklabels([])
    if xlabel:
        ax.set_xlabel("petal length $x_3$ (cm)", fontsize=7)


def tag(ax, text):
    """Label above the frame, where it cannot sit on the fill."""
    ax.text(0.0, 1.015, text, transform=ax.transAxes, va="bottom", ha="left",
            fontsize=6.9, color=INK)


def main():
    X, y, model, sc, xx, yy, region = build()
    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.06),
                             gridspec_kw=dict(wspace=0.10, left=0.062,
                                              right=0.995, top=0.905,
                                              bottom=0.155))
    base = np.array([BLUE, ORANGE, GREEN])

    # 1 - only what was measured
    ax = axes[0]
    frame(ax, ylabel=True, xlabel=True)
    for k, c in enumerate(base):
        m = y == k
        ax.scatter(X[m, 0], X[m, 1], s=8, color=c, edgecolor="white",
                   linewidth=0.25, zorder=3)
    tag(ax, "(a) measured")

    # 2 - the lattice that is asked
    ax = axes[1]
    frame(ax, xlabel=True)
    gx, gy = np.meshgrid(np.linspace(*XLIM, 21), np.linspace(*YLIM, 14))
    lab = model.predict(sc.transform(np.c_[gx.ravel(), gy.ravel()]))
    ax.scatter(gx.ravel(), gy.ravel(), s=3.2, c=base[lab], alpha=0.62,
               linewidths=0, zorder=2)
    tag(ax, "(b) asked")

    # 3 - the answer, and the lines where it changes
    ax = axes[2]
    frame(ax, xlabel=True)
    wash = ListedColormap([matplotlib.colors.to_hex(
        matplotlib.colors.to_rgba(c, 0.22), keep_alpha=True) for c in base])
    ax.contourf(xx, yy, region, levels=[-0.5, 0.5, 1.5, 2.5], cmap=wash,
                antialiased=True)
    W, b = model.coef_, model.intercept_
    xs = np.linspace(*XLIM, 200)
    zs = (xs - sc.mean_[0]) / sc.scale_[0]
    for i, j in ((0, 1), (1, 2)):
        dw, db = W[i] - W[j], b[i] - b[j]
        ys = (-(dw[0] * zs + db) / dw[1]) * sc.scale_[1] + sc.mean_[1]
        ax.plot(xs, ys, color=INK, lw=0.8, ls=(0, (3.2, 2.2)), alpha=0.8,
                zorder=3)
    for k, c in enumerate(base):
        m = y == k
        ax.scatter(X[m, 0], X[m, 1], s=6.5, color=c, edgecolor="white",
                   linewidth=0.22, zorder=4)
    tag(ax, "(c) answered")

    out = Path(__file__).resolve().parent / "figs"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "concept_stages.png", dpi=420, facecolor="white")
    print("saved", out / "concept_stages.png")


if __name__ == "__main__":
    main()
