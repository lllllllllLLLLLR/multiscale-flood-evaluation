# scikit-learn ML Labs — Classification, Regression, Evaluation

Hands-on machine-learning lab notebooks for the **Hands-on Machine Learning (HoML)** M1 course — scikit-learn classification / regression / evaluation labs, in-class optimization and regularization exercises, and an in-progress final project on tabular mini-cube modelling.

## Highlights
- **Scikit-learn fundamentals** — end-to-end classification (kNN / GaussianNB / GridSearchCV with PCA), regression, and model-evaluation pipelines (precision/recall/F1, ROC, PR curves, confusion matrices).
- **Optimization & regularization from scratch** — gradient descent, coding-your-own Lasso, SVM, and lecture demos showing how coefficient magnitude collapses as `lambda` grows.
- **Final project (in-progress)** — a mini-cube forecasting / classification pipeline: data preparation, two baseline models (`version0/`), and a later data-processing + evaluation iteration (`latest/`). Uses `deap` for an evolutionary model search and `xarray` for labelled mini-cubes.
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
- Coursework / lab exercises for the HoML M1 course at Université Paris-Saclay.
- The final project is **in-progress** (never finished); `latest/` notebooks have had their large base64 outputs stripped to keep the repo small — rerun them to regenerate figures.
- CLASS_3 and CLASS_4 course folders contained only lecture PDFs / slides (no code submitted).
- Earlier iterative drafts of the final project (duplicated `_副本` notebooks and loose top-level `model*.ipynb`) were pruned; the two kept snapshots above are the cleanest versions.
