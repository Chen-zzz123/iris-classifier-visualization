# What the Two Iris Classifiers Actually Predict

**Sihan Chen** · Student ID 2025681073 · Python Programming, Project 2

Decision regions, a 3D decision plane, a probability volume, and a replay of 301 saved
training states — all drawn from the supplied Iris pipeline. Four required plotting tasks
plus one explained extension.

<p align="center">
  <img src="project2-visualization-student/outputs/logistic_regions.png" width="440">
  <img src="project2-visualization-student/outputs/forest_regions.png" width="440">
</p>

Left: logistic regression, right: a 100-tree random forest, on the same 160×120 probe grid
(19,200 model inputs, wider than the data so each region's edge stays visible). Dots are the
measured flowers at full saturation; backgrounds are the same hue whitened to 10–15 %, so a
flower that disagrees with its own background is visible at a glance.

<p align="center">
  <img src="project2-visualization-student/outputs/boundary_3d.png" width="430">
  <img src="project2-visualization-student/outputs/probability_3d.png" width="430">
</p>

The binary model's `s = 0` plane, and the same model asked for `P(virginica)` over a
768-point probe lattice on a fixed 0–1 colour scale.

<p align="center">
  <img src="project2-visualization-student/outputs/learning_replay.png" width="900">
</p>

Six of the 301 saved `(W, b)` states, plus the accuracy curves — the map settles long before
the score does.

## Results

| Quantity | Value |
| --- | --- |
| Logistic regression, held-out | 41/45 = 91.1 % |
| Random forest, held-out | 43/45 = 95.6 % |
| Logistic errors | petal length 4.5–5.6 cm, width 1.4–1.7 cm, winning `p` 0.547–0.62 |
| Binary 3D model (in-sample, 100 flowers) | 97/100 |
| `q` at `(3.00, 5.00, 1.57)` cm | 0.5001 |
| Flowers with `0.2 < q < 0.8` | 26/100 |
| Grid cells changing label, epoch 0 → 300 | 81.2 % |
| Validation accuracy, peak / final | 95.6 % (epoch 125) / 91.1 % (epoch 300) |

The 4.9-point gap between the two classifiers is **one flower out of 45** (2.2 points each) —
not a ranking. The random forest wins on the held-out split, but the two agree almost
everywhere on the grid; the disagreement is confined to the diagonal band where versicolor
and virginica overlap.

## Run it

```bash
cd project2-visualization-student
python -m pip install -r requirements.txt
python main.py --completed
```

Writes all eight figures into `outputs/` in about 8 s (measured: 7.7 s).
`--completed` exits with status 1 if
any required plotting call still raises `NotImplementedError`, so a clean exit means every
task drew something. Tested with Python 3.13, numpy 2.5, matplotlib 3.11, scikit-learn 1.9.

## Layout

```
README.md                          this page
report_template/                   the submitted report, in the SZU experiment-report format
├── main.tex                       cover + 4-page body + grading page (XeLaTeX)
├── figs/concept_stages.png        Figure 1, drawn by make_concept.py
└── make_concept.py
report/project2_report.pdf         earlier paper-style write-up (5 pages, also included)
report/project2_report.tex         its XeLaTeX source
project2-visualization-student/
├── main.py                        supplied pipeline + call to the extension
├── tasks.py                       the four required functions (+ draw_frame hook)
├── extension.py                   task 4 replay: contact sheet + GIF
├── requirements.txt
├── data/                          learning_history.csv, learning_states.npz
├── outputs/                       eight generated figures
└── README.md                      reproducibility notes, one section per figure
```

## The report

Two versions are included. `report_template/main.tex` is the one submitted: it uses the
School of AI's experiment-report template (Chinese cover, English body, grading page) and
keeps the body to four pages, inside the five-page limit. `report/` holds an earlier
free-standing write-up of the same work, kept because it states the method at more length.

`report_template/main.tex` compiles on its own — `\graphicspath` looks in `figs/` first
and falls back to `project2-visualization-student/outputs/`, so the same file works in this
repository and as a standalone Overleaf project. Compile with XeLaTeX, twice.

## Notes

- The supplied pipeline (split seed, scaler, model settings, grid limits) is unchanged.
  Two lines were added to `main.py`: it calls `extension.replay_states(...)` after the four
  tasks, and `savefig` uses `bbox_inches="tight"` to drop dead margins.
- **Task 3's `classes_` is `[1, 2]`, so virginica is column 1, not column 2.** The code looks
  the column up from `classes_` rather than assuming an index.
- The 3D plane is solved for `x3` (petal length) rather than `x4`, which keeps the whole
  patch inside the plotted box instead of clipping it at the axes.
- The probability panels use `contourf`, not smooth shading: the forest's probabilities are
  quantised by its tree votes, and flat contours show that honestly.
- The four lecture excerpts the assignment supplied (`task-sources/`) are course material and
  are not redistributed here; the code does not read them.

`project2-visualization-student/README.md` has the per-figure detail, the design decisions,
and every number quoted above.
