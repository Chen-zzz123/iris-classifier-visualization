"""Task #4 extension - replay the saved states of the classifier while it trains.

Question this answers
---------------------
*How does the predicted-region map change during training, and does the validation
accuracy agree with what the map shows?*

The supplied ``data/learning_states.npz`` stores 301 (W, b) pairs - one per epoch -
and ``data/learning_history.csv`` stores the matching train/validation accuracy.
Nothing is retrained here: each frame simply re-runs ``argmax(z W + b)`` on the same
petal-length / petal-width grid, so any visible movement of the boundary is caused
by the parameters alone.  Replaying is also a sanity check on the accuracy curves:
if a curve jumps, the matching map should visibly change.

Outputs
-------
``outputs/learning_replay.png``  contact sheet: six states + the accuracy curves
``outputs/learning_replay.gif``  the same states as an animation (every 3rd epoch)

Run standalone with ``python extension.py``, or through ``python main.py`` which
calls :func:`replay_states` with the already fitted scaler and split.
"""

from pathlib import Path
import csv

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib import animation
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tasks import (draw_frame, CLASS_COLORS, CLASS_NAMES, REGION_COLORS,
                   INK, MUTED, GRID)

HERE = Path(__file__).resolve().parent
STATES = HERE / "data" / "learning_states.npz"
HISTORY = HERE / "data" / "learning_history.csv"

# epochs shown as still frames; chosen where the accuracy curve changes slope
KEY_EPOCHS = (0, 5, 15, 60, 150, 300)


def load_history(path=HISTORY):
    """Read ``epoch, train_accuracy, val_accuracy`` into three float arrays."""
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    epoch = np.array([float(r["epoch"]) for r in rows])
    train = np.array([float(r["train_accuracy"]) for r in rows])
    val = np.array([float(r["val_accuracy"]) for r in rows])
    return epoch, train, val


def build_pipeline():
    """Rebuild exactly the supplied pipeline: same split, same scaler."""
    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target
    train, val = train_test_split(np.arange(len(y)), test_size=0.3,
                                  stratify=y, random_state=42)
    scaler = StandardScaler().fit(X[train])
    return X, y, train, val, scaler


def class_map(state, probes_std, shape):
    """Winning species of one saved state on already standardised probes."""
    W, b = state
    return (probes_std @ W + b).argmax(axis=1).reshape(shape)


def replay_states(out, scaler, train, val, xx, yy):
    """Write the contact sheet and the animation for Task #4.

    Parameters
    ----------
    out : Path or str - output directory.
    scaler : fitted ``StandardScaler`` on the training split (2 petal features).
    train, val : index arrays of the supplied split, used for the accuracy curves.
    xx, yy : the (120, 160) probe meshgrid already used by Task #1, in cm.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    X, y, _, _, scaler_local = build_pipeline()
    scaler = scaler if scaler is not None else scaler_local

    states = np.load(STATES)
    W, b = states["weights"], states["biases"]
    epoch, acc_train, acc_val = load_history()

    grid_raw = np.c_[xx.ravel(), yy.ravel()]      # (19200, 2) in cm
    grid_std = scaler.transform(grid_raw)         # saved states expect z-scores
    X_std = scaler.transform(X)
    shape = xx.shape

    # ---------------------------------------------------------------- stills
    fig = plt.figure(figsize=(14.5, 7.4))
    gs = GridSpec(2, 4, figure=fig, hspace=0.28, wspace=0.14,
                  left=0.075, right=0.975, top=0.855, bottom=0.155)

    cells = [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1)]
    panels = []
    for (r, c), e in zip(cells, KEY_EPOCHS):
        ax = fig.add_subplot(gs[r, c])
        draw_frame(ax, (W[e], b[e]), grid_std, shape, X_std, y,
                   title=f"epoch {e}   val {acc_val[e] * 100:.1f}%")
        panels.append(((r, c), ax))

    # units: the saved states work in z-scores, so label the outer panels only
    for (r, c), ax in panels:
        if r == 1:
            ax.set_xlabel("petal length $x_3$ (standardised)", color=INK, fontsize=9)
        if c == 0:
            ax.set_ylabel("petal width $x_4$ (standardised)", color=INK, fontsize=9)
        ax.tick_params(labelsize=7, colors=MUTED, length=2)

    # one shared legend under the six maps
    handles = [Line2D([], [], linestyle="", marker="o", markersize=7,
                      markerfacecolor=col, markeredgecolor="white", label=name)
               for name, col in zip(CLASS_NAMES, CLASS_COLORS)]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.05, 0.005),
               ncol=3, frameon=False, fontsize=9, labelcolor=INK,
               title="measured species (all 150 flowers)", title_fontsize=9)

    # ------------------------------------------------------------ accuracy
    axa = fig.add_subplot(gs[1, 2:])
    axa.plot(epoch, acc_val * 100, color=CLASS_COLORS[2], lw=2.0, label="validation")
    axa.plot(epoch, acc_train * 100, color=CLASS_COLORS[1], lw=2.0, ls="--",
             label="training")
    axa.scatter([epoch[e] for e in KEY_EPOCHS], [acc_val[e] * 100 for e in KEY_EPOCHS],
                s=55, color=CLASS_COLORS[2], edgecolors="white", linewidths=1.2, zorder=4)
    for e, (dx, dy) in zip((KEY_EPOCHS[0], KEY_EPOCHS[3]), ((17, -4), (0, -17))):
        axa.annotate(f"{acc_val[e] * 100:.0f}%", (epoch[e], acc_val[e] * 100),
                     textcoords="offset points", xytext=(dx, dy), ha="center",
                     fontsize=8.5, color=MUTED)
    axa.axhline(100 * 41 / 45, color="#B9BEC7", lw=1.0, ls=":")
    axa.set_xlabel("epoch (saved state)", color=INK, fontsize=10)
    axa.set_ylabel("accuracy (%)", color=INK, fontsize=10)
    axa.set_ylim(20, 102)
    axa.set_xlim(0, 300)
    axa.set_title("Accuracy of the saved states", color=INK, fontsize=11, loc="left", pad=8)
    axa.legend(loc="lower right", frameon=True, framealpha=0.92,
               edgecolor="#DDE1E7", fontsize=8.5, labelcolor=INK)
    axa.grid(True, color=GRID, lw=0.8)
    axa.set_axisbelow(True)
    for side in ("top", "right"):
        axa.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axa.spines[side].set_color("#B9BEC7")
    axa.tick_params(colors=MUTED, labelsize=8)

    fig.suptitle("Task #4 - replaying 301 saved classifier states: the regions grow, "
                 "then stop moving",
                 x=0.055, ha="left", fontsize=13.5, color=INK)
    sheet = out / "learning_replay.png"
    fig.savefig(sheet, dpi=160, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print("SAVED learning_replay (contact sheet)")

    # ------------------------------------------------------------- animation
    step = 3
    frames = list(range(0, len(epoch), step))
    fig_a = plt.figure(figsize=(5.2, 4.4))
    ax = fig_a.add_subplot(111)
    fig_a.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.04)

    def update(i):
        ax.clear()
        draw_frame(ax, (W[i], b[i]), grid_std, shape, X_std, y,
                   title=f"epoch {i:3d}    validation {acc_val[i] * 100:5.1f}%")
        return []

    anim = animation.FuncAnimation(fig_a, update, frames=frames, interval=55, blit=False)
    gif = out / "learning_replay.gif"
    anim.save(gif, writer=animation.PillowWriter(fps=18), dpi=100)
    plt.close(fig_a)
    print(f"SAVED learning_replay.gif ({len(frames)} frames)")

    # ------------------------------------------------------ numbers for the report
    early, late = class_map((W[KEY_EPOCHS[0]], b[KEY_EPOCHS[0]]), grid_std, shape), \
        class_map((W[KEY_EPOCHS[-1]], b[KEY_EPOCHS[-1]]), grid_std, shape)
    changed = float((early != late).mean()) * 100
    print(f"  cells whose predicted species changed between epoch 0 and 300: {changed:.1f}%")
    print(f"  final state: train {acc_train[-1] * 100:.1f}%  val {acc_val[-1] * 100:.1f}%")


def main(out="outputs"):
    X, y, train, val, scaler = build_pipeline()
    xx, yy = np.meshgrid(np.linspace(0.6, 7.3, 160), np.linspace(-0.1, 2.8, 120))
    replay_states(out, scaler, train, val, xx, yy)


if __name__ == "__main__":
    main()
