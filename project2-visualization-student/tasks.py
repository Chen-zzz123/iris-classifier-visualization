"""Plotting layer for Project 2 - what the fitted Iris classifiers predict.

Design rules kept everywhere in this file
-----------------------------------------
1.  **Draw, never fit.**  Every function receives an already fitted model or the
    arrays that model produced, plus the raw measured flowers.  Scaling, splitting
    and fitting all live in ``main.py``, so the same drawing code can be reused for
    another model or another grid without editing it.
2.  **One colour per species, always.**  ``CLASS_COLORS`` is used for measured
    flowers and for the dark end of the probability ramps; ``REGION_COLORS`` uses
    the same hue, whitened, for the predicted background.  A reader who learns the
    mapping in Figure 1 can read every later figure.
3.  **Units on every axis.**  Petal length ``x3`` and petal width ``x4`` are in
    centimetres (Task 1); sepal width ``x2``, petal length ``x3`` and petal width
    ``x4`` are in centimetres (Tasks 2-3).
4.  **Fixed scales when comparing.**  Class probabilities always use ``vmin=0,
    vmax=1`` so a pale panel really means "unlikely" and not "smaller maximum".
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# ---------------------------------------------------------------------------
# Shared palette / typography
# ---------------------------------------------------------------------------
CLASS_NAMES = ("setosa", "versicolor", "virginica")

CLASS_COLORS = ("#3B6EA5", "#DE8A3B", "#4E9A51")          # measured flowers
REGION_COLORS = ("#E3EBF5", "#FBEAD6", "#E1F0E2")         # predicted background
INK = "#25292F"
MUTED = "#6B7280"
GRID = "#E5E8ED"

# probability ramps: whitened -> the colour of the class being measured
PROB_CMAPS = tuple(
    LinearSegmentedColormap.from_list(f"p_{name}", ["#FFFFFF", color])
    for name, color in zip(CLASS_NAMES, CLASS_COLORS)
)
# q = P(virginica): versicolor orange -> white -> virginica green
Q_CMAP = LinearSegmentedColormap.from_list("q_virginica", ["#DE8A3B", "#FBF3EA", "#4E9A51"])



def _style_2d(ax, grid=True):
    """Quiet background + light grid + only the bottom/left spines."""
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#B9BEC7")
    ax.tick_params(colors=MUTED, labelsize=9, length=3)
    if grid:
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)


def _region_edges(xx, yy, region):
    """Segments along the border between neighbouring cells with different labels.

    A contour line alone is smooth but hides where the grid actually changes its
    mind; drawing the cell borders shows the resolution of the probe grid as well
    as the location of the boundary.  Borders sit halfway between two cell centres.
    """
    dx = xx[0, 1] - xx[0, 0]
    dy = yy[1, 0] - yy[0, 0]

    rows, cols = np.nonzero(region[:, :-1] != region[:, 1:])     # vertical borders
    x_mid = (xx[rows, cols] + xx[rows, cols + 1]) / 2.0
    y_cen = yy[rows, cols]
    vertical = np.stack([np.c_[x_mid, y_cen - dy / 2], np.c_[x_mid, y_cen + dy / 2]], axis=1)

    rows, cols = np.nonzero(region[:-1, :] != region[1:, :])     # horizontal borders
    x_cen = xx[rows, cols]
    y_mid = (yy[rows, cols] + yy[rows + 1, cols]) / 2.0
    horizontal = np.stack([np.c_[x_cen - dx / 2, y_mid], np.c_[x_cen + dx / 2, y_mid]], axis=1)

    return np.concatenate([vertical, horizontal])


def _species_handles(extra=None, markersize=7):
    """Legend handles for the three measured species (plus optional patches)."""
    handles = [
        Line2D([], [], linestyle="", marker="o", markersize=markersize,
               markerfacecolor=color, markeredgecolor="white", markeredgewidth=1.0,
               label=name)
        for name, color in zip(CLASS_NAMES, CLASS_COLORS)
    ]
    return handles + list(extra or [])


# ---------------------------------------------------------------------------
# Task #1, slides 43-46 - 2D decision regions
# ---------------------------------------------------------------------------
def plot_regions(ax, xx, yy, region, X, y):
    """Draw the predicted species regions with the measured flowers on top.

    Parameters
    ----------
    ax : matplotlib Axes
    xx, yy : (120, 160) arrays
        Probe coordinates in cm: ``xx`` is petal length ``x3``, ``yy`` petal
        width ``x4``.  They come from ``main.py`` so both classifiers share them.
    region : (120, 160) int array
        Winning species at each probe, i.e. ``model.classes_[p.argmax(1)]``
        reshaped back onto the grid.  Values are class IDs 0/1/2.
    X : (150, 2) array
        Raw petal measurements for *all* flowers (length, width) in cm.  Every
        flower is drawn, not only the training rows, so the overlap of the two
        species is visible.
    y : (150,) array
        Measured species ID 0/1/2, used for the marker colour.
    """
    ax.contourf(xx, yy, region, levels=[-0.5, 0.5, 1.5, 2.5],
                colors=REGION_COLORS, antialiased=True, zorder=1)
    ax.add_collection(LineCollection(_region_edges(xx, yy, region),
                                     colors=INK, linewidths=0.6, alpha=0.30, zorder=2))
    ax.scatter(X[:, 0], X[:, 1], c=[CLASS_COLORS[k] for k in y],
               s=40, edgecolors="white", linewidths=1.0, zorder=3)

    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())
    ax.set_xlabel("petal length $x_3$ (cm)", color=INK, fontsize=11)
    ax.set_ylabel("petal width $x_4$ (cm)", color=INK, fontsize=11)
    ax.set_title("Predicted species regions", color=INK, fontsize=12, loc="left", pad=8)
    _style_2d(ax)

    ax.legend(handles=_species_handles(
                  [Patch(facecolor=REGION_COLORS[1], edgecolor="#CFD4DC",
                         label="predicted region")]),
              loc="lower right", frameon=True, framealpha=0.92, edgecolor="#DDE1E7",
              fontsize=9, labelcolor=INK, borderpad=0.7, handletextpad=0.6)


# ---------------------------------------------------------------------------
# Task #1, slides 47-49 - one probability map per species
# ---------------------------------------------------------------------------
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    """Draw one ``P(species)`` panel per class on a common 0-1 scale.

    Parameters
    ----------
    axes : sequence of 3 Axes
    xx, yy : (120, 160) arrays, same probe grid as ``plot_regions``.
    probabilities : (120, 160, 3) array
        ``model.predict_proba`` reshaped onto the grid.  **Column k belongs to
        ``model.classes_[k]``, which is not necessarily 0/1/2 in order** - the
        caller passes ``class_names`` in that same model order, so index k is
        simply ``class_names[k]``.  Reading the probability rows this way also
        makes the function work for a binary model.
    class_names : sequence of str, e.g. ``iris.target_names``.
    """
    for k, (ax, name) in enumerate(zip(axes, class_names)):
        p = probabilities[..., k]
        # filled contours at 21 levels: the random forest's probabilities are
        # quantised by its tree votes, and flat contours show that honestly,
        # while the logistic ramp still looks continuous.  The 0-1 limits are
        # fixed so the three panels stay directly comparable.
        im = ax.contourf(xx, yy, p, levels=np.linspace(0.0, 1.0, 21),
                         cmap=PROB_CMAPS[k], vmin=0.0, vmax=1.0, antialiased=True)

        # the 0.5 line: where this species stops being the more likely one
        ax.contour(xx, yy, p, levels=[0.5], colors=INK, linewidths=1.0,
                   linestyles=[(0, (4, 3))], alpha=0.65)

        cb = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.03, ticks=[0, 0.5, 1])
        cb.ax.tick_params(labelsize=8, colors=MUTED)
        cb.outline.set_edgecolor("#DDE1E7")
        cb.set_label(rf"$p$({name})", fontsize=9, color=MUTED, labelpad=2)

        ax.set_xlim(xx.min(), xx.max())
        ax.set_ylim(yy.min(), yy.max())
        ax.set_title(f"$p$({name} | $x_3, x_4$)", color=INK, fontsize=11, loc="left", pad=8)
        ax.set_xlabel("petal length $x_3$ (cm)", color=INK, fontsize=10)
        if k == 0:
            ax.set_ylabel("petal width $x_4$ (cm)", color=INK, fontsize=10)
        else:
            ax.set_yticklabels([])
        _style_2d(ax)


# ---------------------------------------------------------------------------
# Task #2, slides 50-52 - the 0.5 decision plane in 3D
# ---------------------------------------------------------------------------
def _plane_mesh(model, X, n=14):
    """Mesh of the ``w . x + b = 0`` plane, parametrised by ``x2`` and ``x4``.

    Solving for ``x3`` instead of ``x4`` keeps every vertex inside the plotted
    petal-length range, so the plane appears as one clean patch rather than a
    fragment clipped by the axes box.  All three axes stay in raw centimetres
    because the supplied binary model was fitted on raw units.
    """
    w = model.coef_[0]
    b = float(model.intercept_[0])
    x2 = np.linspace(X[:, 0].min(), X[:, 0].max(), n)
    x4 = np.linspace(X[:, 2].min(), X[:, 2].max(), n)
    G2, G4 = np.meshgrid(x2, x4)
    G3 = -(w[0] * G2 + w[2] * G4 + b) / w[1]
    return G2, G3, G4, w, b


def plot_boundary_3d(ax, model, X, y):
    """Observed flowers plus the plane where ``P(virginica) = 0.5``.

    Parameters
    ----------
    ax : 3D Axes
    model : fitted binary ``LogisticRegression`` on raw centimetres, fitted to the
        100 versicolor + virginica flowers (``classes_ == [1, 2]``).
    X : (100, 3) array - sepal width ``x2``, petal length ``x3``, petal width ``x4``.
    y : (100,) array - species ID 1 (versicolor) or 2 (virginica).
    """
    G2, G3, G4, w, b = _plane_mesh(model, X)
    ax.plot_surface(G2, G3, G4, color="#5C6675", alpha=0.28, linewidth=0,
                    antialiased=True, shade=False)
    ax.plot_wireframe(G2, G3, G4, rstride=2, cstride=2, color="#5C6675",
                      linewidth=0.5, alpha=0.35)

    for k, (name, color) in enumerate(zip(CLASS_NAMES[1:], CLASS_COLORS[1:])):
        m = y == (k + 1)
        ax.scatter(X[m, 0], X[m, 1], X[m, 2], color=color, s=26, alpha=0.85,
                   edgecolors="white", linewidths=0.5, depthshade=False, label=name)

    ax.set_xlabel("sepal width $x_2$ (cm)", color=INK, labelpad=6, fontsize=10)
    ax.set_ylabel("petal length $x_3$ (cm)", color=INK, labelpad=8, fontsize=10)
    ax.set_zlabel("petal width $x_4$ (cm)", color=INK, labelpad=6, fontsize=10)
    ax.set_title("The $P(\\mathrm{virginica})=0.5$ plane in three measured features",
                 color=INK, fontsize=12, loc="left", pad=18)
    ax.view_init(elev=20, azim=-56)
    ax.set_box_aspect((1.0, 1.15, 0.78), zoom=1.08)
    for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
        pane.pane.set_facecolor("white")
        pane.pane.set_edgecolor("#DDE1E7")
    ax.tick_params(colors=MUTED, labelsize=8)

    equation = (rf"$s = {w[0]:.3f}x_2 {w[1]:+.3f}x_3 {w[2]:+.3f}x_4 {b:+.3f}$"
                "\n" r"$s = 0 \;\Leftrightarrow\; P(\mathrm{virginica}) = 0.5$")
    ax.text2D(0.02, 0.98, equation, transform=ax.transAxes, va="top", fontsize=8.5,
              color=INK, bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                                   edgecolor="#DDE1E7", alpha=0.9))
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.92), frameon=True,
              framealpha=0.9, edgecolor="#DDE1E7", fontsize=9, labelcolor=INK)


# ---------------------------------------------------------------------------
# Task #3, slide 53 - probability across the whole 3D space
# ---------------------------------------------------------------------------
def plot_probability_3d(ax, model, X, y, shape=(8, 12, 8)):
    """Colour a 3D probe grid by ``q = P(virginica)`` on a fixed 0-1 scale.

    A probe is a *chosen* model input, not a measurement: the grid is synthetic,
    which is why every probe is drawn as a small solid dot while the 100 measured
    flowers are drawn as hollow rings.

    ``model.classes_`` is ``[1, 2]`` for this binary fit, so virginica is column
    **1** here - not column 2 as in the three-species figures.  The column is
    looked up from ``classes_`` instead of being hard-coded.
    """
    x2 = np.linspace(X[:, 0].min(), X[:, 0].max(), shape[0])
    x3 = np.linspace(X[:, 1].min(), X[:, 1].max(), shape[1])
    x4 = np.linspace(X[:, 2].min(), X[:, 2].max(), shape[2])
    G2, G3, G4 = np.meshgrid(x2, x3, x4, indexing="ij")
    probes = np.c_[G2.ravel(), G3.ravel(), G4.ravel()]

    p = model.predict_proba(probes)
    col = int(np.where(model.classes_ == 2)[0][0])        # virginica column
    q = p[:, col]
    print(f"  probability_3d: {probes.shape[0]} probes, "
          f"q in [{q.min():.3f}, {q.max():.3f}], virginica column {col}")

    ax.scatter(probes[:, 0], probes[:, 1], probes[:, 2], c=q, cmap=Q_CMAP,
               vmin=0.0, vmax=1.0, s=18, alpha=0.75, linewidths=0, depthshade=True)

    # the same 0.5 surface from Task 2, drawn faintly so q can be read against it
    G2p, G3p, G4p, _, _ = _plane_mesh(model, X)
    ax.plot_surface(G2p, G3p, G4p, color="#8C94A3", alpha=0.12, linewidth=0,
                    antialiased=True, shade=False)

    for k, (name, color) in enumerate(zip(CLASS_NAMES[1:], CLASS_COLORS[1:])):
        m = y == (k + 1)
        ax.scatter(X[m, 0], X[m, 1], X[m, 2], facecolors="none", edgecolors=color,
                   s=52, linewidths=1.3, depthshade=False, label=f"{name} (measured)")

    ax.set_xlabel("sepal width $x_2$ (cm)", color=INK, labelpad=6, fontsize=10)
    ax.set_ylabel("petal length $x_3$ (cm)", color=INK, labelpad=8, fontsize=10)
    ax.set_zlabel("petal width $x_4$ (cm)", color=INK, labelpad=6, fontsize=10)
    ax.set_title(r"$q = P(\mathrm{virginica})$ at every probe, fixed 0-1 colour scale",
                 color=INK, fontsize=11.5, loc="left", pad=18)
    ax.view_init(elev=20, azim=-56)
    ax.set_box_aspect((1.0, 1.15, 0.78), zoom=1.08)
    for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
        pane.pane.set_facecolor("white")
        pane.pane.set_edgecolor("#DDE1E7")
    ax.tick_params(colors=MUTED, labelsize=8)

    sm = plt.cm.ScalarMappable(norm=Normalize(0.0, 1.0), cmap=Q_CMAP)
    sm.set_array([])
    cb = ax.figure.colorbar(sm, ax=ax, shrink=0.55, pad=0.08, ticks=[0, 0.5, 1])
    cb.set_label(r"$q = P(\mathrm{virginica})$", color=MUTED, fontsize=9)
    cb.ax.tick_params(labelsize=8, colors=MUTED)
    cb.outline.set_edgecolor("#DDE1E7")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.94), frameon=True,
              framealpha=0.9, edgecolor="#DDE1E7", fontsize=8.5, labelcolor=INK)


# ---------------------------------------------------------------------------
# Task #4, slides 54-57 - replay the saved states of a softmax classifier
# ---------------------------------------------------------------------------
def draw_frame(ax, state, grid, shape, X, y, title=None):
    """Draw one replay frame from a saved ``(W, b)`` pair - no retraining.

    Parameters
    ----------
    ax : 2D Axes
    state : tuple ``(W, b)`` with ``W.shape == (2, 3)`` and ``b.shape == (3,)``.
        The saved states expect **standardised** petal measurements in the order
        ``[petal length, petal width]``, so the caller standardises.
    grid : (N, 2) array of *standardised* probes, ``N == shape[0] * shape[1]``.
    shape : ``(ny, nx)`` target shape of the class map; must match the meshgrid.
    X : (150, 2) array of *standardised* measured flowers, same column order.
    y : (150,) measured species ID, used for the marker colour.
    title : optional panel title.

    The forward pass here is the same arithmetic as scikit-learn's softmax
    classifier (``argmax(z W + b)``); no ``predict`` call is needed, which is what
    makes replaying 301 saved states cheap.
    """
    W, b = state
    logits = grid @ W + b                      # (N, 3)
    labels = logits.argmax(axis=1).reshape(shape)

    ax.contourf(grid[:, 0].reshape(shape), grid[:, 1].reshape(shape), labels,
                levels=[-0.5, 0.5, 1.5, 2.5], colors=REGION_COLORS,
                antialiased=True, zorder=1)
    ax.scatter(X[:, 0], X[:, 1], c=[CLASS_COLORS[k] for k in y], s=12,
               edgecolors="white", linewidths=0.4, zorder=3)
    ax.set_xlim(grid[:, 0].min(), grid[:, 0].max())
    ax.set_ylim(grid[:, 1].min(), grid[:, 1].max())
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_color("#D5DAE1")
        ax.spines[side].set_linewidth(0.9)
    if title:
        ax.set_title(title, color=INK, fontsize=10, loc="left", pad=6)
