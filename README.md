# Multiscale Flood Probability Evaluation

The flood prediction project combines a coarse score on an ERA5 grid with finer spatial prediction. The archived notebooks cover preparation and modelling experiments. The audit below compares two intermediate runs without loading the training corpus.

[Inspect the grid checks](final-project/audit_scores.py) · [Project index](https://github.com/lllllllllLLLLLR/lllllllllLLLLLR#projects-by-research-area) · December 2025 prediction runs · Nov – Dec 2025 source files · GitHub, Oct 2026

![Spatial comparison → Align grids → Mask invalid cells → Threshold at 0.5 → Compare labels](docs/figures/method.svg)

## What to check

At a threshold of 0.5 the two historical grids disagreed on about 40.90% of valid comparisons. To measure errors, align both predictions with observed labels over the same time window.

Run `python -m unittest discover -s final-project -p test_scores.py` with SciPy and NumPy for a synthetic grid check.

## Archived flood workflow

Start Jupyter at the repository root or in `final-project/version0`. Set `FLOOD_RAW_DIR` to an authorized directory of extracted NetCDF files and `FLOOD_OUTPUT_DIR` to a separate writable workspace. The preparation notebook checks all five required inputs before opening them. No automatic download is attempted. Use a fresh output directory to avoid replacing derived arrays.

The first-stage classifier learns median imputation inside its training pipeline. The checkpoint stores the fitted pipeline only. Recreate the dataset wrapper with matching features before loading a trusted local checkpoint. The synthetic fit and checkpoint test runs via `python -m unittest discover -s final-project/version0 -p test_checkpoint.py`. Full training and second-stage prediction have separate data and compute requirements.

## Comparing spatial predictions · December 2025 runs

I compared two stage-one score files across **74 time steps × 45 latitudes × 57 longitudes**. At a 0.5 threshold the two runs disagreed on **40.90% of 189,810 grid cells**. Their mean absolute probability difference was 0.4103. This measures sensitivity to the choice of run. Ranking the models requires aligned reference labels.

The original outputs are private. The public test builds small synthetic NetCDF files in a temporary directory, including a shifted latitude and an invalid probability.

```bash
python -m pip install numpy scipy
python -m unittest discover -s final-project -p test_scores.py
```

With two authorized files, run `python final-project/audit_scores.py first.nc second.nc --threshold 0.5`. Each must contain a finite `M1_score_ERA5` probability array in time, latitude, longitude order. Coordinates, units and calendars must match. A failed alignment check stops the comparison.

## What’s inside
- **Scikit-learn fundamentals** — end-to-end classification (kNN / GaussianNB / GridSearchCV with PCA), regression, and model-evaluation pipelines (precision/recall/F1, ROC, PR curves, confusion matrices).
- **Optimization & regularization from scratch** — gradient descent, coding-your-own Lasso, SVM, and lecture demos showing how coefficient magnitude collapses as `lambda` grows.
- **Flood prediction archive** — a mini-cube forecasting / classification pipeline: data preparation, two baseline models (`version0/`), and a later data-processing + evaluation iteration (`latest/`). Uses `deap` for an evolutionary model search and `xarray` for labelled mini-cubes.
- `src/` in `version0/` contains the reusable model / utils helpers.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

## Layout
```
class1-2/
  labs/        TP0–TP3 scikit-learn labs (with solution notebooks for TP1/TP2)
  exercises/   In-class notebooks: gradient descent, Lasso-from-scratch, SVM, regularization demos
final-project/
  version0/    Clean baseline pipeline (data prep, model01, model02, submission) + src/ helpers
  latest/      Later iteration: data.ipynb, data processing+evaluation.ipynb, 3_model02.ipynb
```

## Notes
- The final project is **in-progress** (never finished); `latest/` notebooks have had their large base64 outputs stripped to keep the repo small — rerun them to regenerate figures.
- CLASS_3 and CLASS_4 course folders contained only lecture PDFs / slides (no code submitted).
- Earlier iterative drafts of the final project (duplicated `_副本` notebooks and loose top-level `model*.ipynb`) were pruned; the two kept snapshots above are the cleanest versions.
