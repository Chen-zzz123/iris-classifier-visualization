# Project 2 — Classifier visualisation (submission)

**Sihan Chen** · Student ID 2025681073 · December 2026 · Python Programming, Project 2

Four required plotting tasks plus one explained extension, all on the Iris data with the
supplied pipeline. This README explains how to reproduce every figure and every number in
the report (`report/project2_report.pdf`).

---

## 1. Quick start

```bash
cd project2-visualization-student
python -m pip install -r requirements.txt
python main.py --completed          # writes 8 files into outputs/
```

`--completed` exits with status 1 if any required plotting call still raises
`NotImplementedError`, so a clean exit means all four tasks drew something. Expected output:

```
logistic validation accuracy 0.9111111111111111
forest validation accuracy 0.9555555555555556
SAVED logistic_regions / logistic_probabilities / forest_regions / forest_probabilities
SAVED boundary_3d
  probability_3d: 768 probes, q in [0.001, 1.000], virginica column 1
SAVED probability_3d
SAVED learning_replay (contact sheet)
SAVED learning_replay.gif (101 frames)
  cells whose predicted species changed between epoch 0 and 300: 81.2%
  final state: train 97.1%  val 91.1%
Unfinished plotting calls: 0
```

Tested with Python 3.13, numpy 2.5, matplotlib 3.11, scikit-learn 1.9.
The extension can also be run alone: `python extension.py`.

## 2. What is implemented

| Function (`tasks.py`) | Task | Output |
| --- | --- | --- |
| `plot_regions` | #1, slides 43–46 | `logistic_regions.png`, `forest_regions.png` |
| `plot_probabilities` | #1, slides 47–49 | `logistic_probabilities.png`, `forest_probabilities.png` |
| `plot_boundary_3d` | #2, slides 50–52 | `boundary_3d.png` |
| `plot_probability_3d` | #3, slide 53 | `probability_3d.png` |
| `draw_frame` + `extension.py` | #4, slides 54–57 | `learning_replay.png`, `learning_replay.gif` |

Two lines were added to the supplied `main.py`: it calls `extension.replay_states(...)`
after the four tasks, and `savefig` now uses `bbox_inches="tight"` so the figures have no
dead margin. Nothing else in the supplied pipeline (split seed, scaler, model settings,
grid limits) was changed.

## 3. How each figure is built

**Task 1.** Two features, petal length `X[:,0]` and petal width `X[:,1]` in cm. Stratified
70/30 split with `random_state=42` → 105 training rows, 45 validation rows (15 per species).
`StandardScaler` fitted on the 105 training rows only (mean 3.785 / 1.206 cm, sd 1.776 /
0.774 cm). The 160×120 probe grid spans 0.6–7.3 cm × −0.1–2.8 cm = 19,200 model inputs, wide
enough to show each region's edge. Logistic regression (max_iter=500) and a 100-tree random
forest (random_state=42) are fitted on the *same* standardised training rows.

**Task 2.** A separate binary model: `mask = y > 0` keeps the 100 non-setosa flowers,
`X3 = iris.data[mask][:, [1,2,3]]` gives sepal width `x2`, petal length `x3`, petal width
`x4`, and the model is fitted in **raw centimetres**. The plane `s = 0` is obtained by
solving for `x3` on a grid of `(x2, x4)`; the coefficients are printed in the report
(`w = [-0.607, 2.795, 2.437]`, `b = -15.980`).

**Task 3.** The same binary model is asked at an 8×12×8 = 768-point grid of synthetic
probes. `model.classes_` is `[1, 2]`, so **virginica is column 1** here — the code looks the
column up from `classes_` instead of assuming column 2.

**Task 4.** `data/learning_states.npz` (301 `(W, b)` pairs) and `data/learning_history.csv`
(301 epochs). The saved states expect **standardised** petal measurements, so the same
training scaler is applied to the probe grid and to the flowers; each frame is
`argmax(z @ W + b)` reshaped onto the grid. No model is retrained at any point.
`learning_replay.png` is a contact sheet of six states (epochs 0, 5, 15, 60, 150, 300) with
the accuracy curves; `learning_replay.gif` animates every third epoch.

## 4. Design decisions worth knowing

* **One colour per species, everywhere.** setosa `#3B6EA5`, versicolor `#DE8A3B`,
  virginica `#4E9A51`; predicted backgrounds use the same hues whitened to 10–15 %, so a
  flower that disagrees with its background is visible at a glance.
* **Probabilities always use `vmin=0, vmax=1`,** with one colorbar per class, so a pale
  panel really means "unlikely" and not "smaller maximum in this panel".
* **Class edges are drawn as cell borders** (not a smooth contour) so the 160×120 resolution
  of the probe grid is visible — the stair steps *are* the grid.
* **`contourf`, not `gouraud` shading, in the probability panels:** the forest's
  probabilities are quantised by its tree votes, and flat contours show that honestly.
* **The 3D plane is solved for `x3`,** which keeps the whole patch inside the plotted
  petal-length range instead of clipping it at the axes box.
* **The volume view uses depth shading** so the probe lattice reads as a volume rather than
  a flat pattern.

## 5. Reference numbers (for the report)

| Quantity | Value |
| --- | --- |
| Logistic, held-out | 41/45 = 91.1 % |
| Random forest, held-out | 43/45 = 95.6 % |
| Logistic errors | petal length 4.5–5.6 cm, width 1.4–1.7 cm, `p_win` 0.547–0.62 |
| Binary 3D model, in-sample | 97/100 |
| `q` at `(3.00, 5.00, 1.57)` cm | 0.5001 |
| Flowers with `0.2 < q < 0.8` | 26/100 |
| Grid cells changing label, epoch 0 → 300 | 81.2 % |
| Validation accuracy, peak / final | 95.6 % (epoch 125) / 91.1 % (epoch 300) |

## 6. Repository

Code, figures and report are published at
<https://github.com/Chen-zzz123/iris-classifier-visualization>.

The four lecture excerpts the assignment supplied (`task-sources/`) are course material and
are not redistributed in the public repository. Nothing in the code reads them — `data/` is
all that is needed to run the pipeline.

## 7. Contents

```
project2-visualization-student/
├── main.py                 # supplied pipeline + call to the extension
├── tasks.py                # the four required functions (+ draw_frame hook)
├── extension.py            # Task #4 replay: contact sheet + GIF
├── requirements.txt
├── data/                   # learning_history.csv, learning_states.npz
├── task-sources/           # the four lecture excerpts
└── outputs/                # 8 generated figures
report/
├── project2_report.pdf     # 5-page report
└── project2_report.tex     # source (XeLaTeX)
```
