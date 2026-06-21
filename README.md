<h1 align="center">🌸 PetalScope</h1>

<p align="center">
  <em>A professional, reproducible exploratory data analysis &amp; species
  classification of the classic Iris dataset.</em>
</p>

<p align="center">
  <a href="https://github.com/amunim12/Petal-Scope/actions/workflows/ci.yml"><img src="https://github.com/amunim12/Petal-Scope/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/license-MIT-green.svg" alt="MIT License">
  <img src="https://img.shields.io/badge/code%20style-ruff-261230.svg" alt="Ruff">
  <img src="https://img.shields.io/badge/tested-pytest-0a9edc.svg" alt="pytest">
  <img src="https://img.shields.io/badge/reproducible-Docker-2496ed.svg" alt="Docker">
</p>

---

PetalScope is a small, end-to-end data project built to a professional bar — not
the minimum *load → plot* checklist, but the kind of analysis you would hand a
stakeholder. It pairs a **rigorous EDA** (data-quality auditing, per-class
outlier detection, five publication-quality figures) with a **classification
study** that turns the EDA's central insight into a measured result. Every
written claim is verified against computed output, the analysis lives in an
**installable, tested Python package**, and the whole thing **reproduces in one
Docker command**.

> **TL;DR result:** petal dimensions carry almost all of the species signal — a
> model trained on petals *alone* lands within ~1 point of the full model
> (**96.0%** vs **97.3%** CV accuracy), `setosa` is perfectly separable, and the
> only confusions are between `versicolor` and `virginica`.

## 📊 Highlights

| Pairwise relationships | Decision boundary (petals) |
|:---:|:---:|
| ![Pairplot](reports/figures/01_pairplot.png) | ![Decision boundary](reports/figures/08_decision_boundary.png) |
| **Correlation between features** | **Out-of-fold confusion matrix** |
| ![Correlation heatmap](reports/figures/04_correlation_heatmap.png) | ![Confusion matrix](reports/figures/07_confusion_matrix.png) |

<details>
<summary>More figures (histograms, boxplots, violins, model comparison)</summary>

| | |
|:---:|:---:|
| ![Histograms](reports/figures/02_histograms.png) | ![Boxplots](reports/figures/03_boxplots.png) |
| ![Violins](reports/figures/05_violins.png) | ![CV comparison](reports/figures/06_model_cv_comparison.png) |

</details>

## 🔍 What the analysis covers

**Exploratory data analysis** ([notebook](notebooks/01_exploratory_data_analysis.ipynb))
- Structural inspection incl. `describe()` **broken out by species**.
- Data-quality audit: missing values, the **actual** duplicate row, class balance.
- **Outlier detection via the 1.5×IQR rule computed per feature, per species** —
  a global IQR hides class-local outliers.
- Five consistent figures: pairplot (KDE diagonal), histograms, boxplots with
  jittered raw points, annotated correlation heatmap, violin plots.

**Classification** ([notebook](notebooks/02_classification.ipynb))
- Stratified 5-fold CV for Logistic Regression, k-NN, and a Decision Tree.
- **All-features vs. petals-only** comparison — quantifying how little the
  sepals add.
- Out-of-fold confusion matrix + per-class precision/recall.
- 2D decision boundary on the petal features.

## 📈 Key results

| Model | All 4 features | Petals only |
|-------|:---:|:---:|
| Logistic Regression | 0.953 | 0.953 |
| k-NN (k=5) | **0.973** | 0.960 |
| Decision Tree | 0.953 | 0.953 |

*Stratified 5-fold CV accuracy, `random_state=42`.* `setosa` is never
misclassified (precision = recall = 1.000); all 4 errors out of 150 are
`versicolor` ↔ `virginica`.

## 🗂️ Project structure

```
PetalScope/
├── src/petalscope/          # Installable, documented, tested package
│   ├── config.py            #   constants, palette, styling, paths
│   ├── data.py              #   dataset loading
│   ├── eda.py               #   inspection, quality, outliers, plots
│   └── classifier.py        #   CV models, confusion matrix, boundary
├── notebooks/               # Narrative notebooks (generated + executed)
│   ├── 01_exploratory_data_analysis.py / .ipynb
│   └── 02_classification.py / .ipynb
├── reports/figures/         # The 8 committed figures
├── tests/                   # pytest suite pinning the analytical facts
├── pyproject.toml           # Package metadata, deps, ruff + pytest config
├── Dockerfile               # One-command reproducible build
└── .github/workflows/ci.yml # Lint + test on every push
```

The notebooks are kept in sync with their `.py` sources via
[jupytext](https://jupytext.readthedocs.io/) (percent format) and executed with
`nbconvert`, so committed outputs always match the code.

## 🚀 Quickstart

```bash
git clone https://github.com/amunim12/Petal-Scope.git
cd Petal-Scope
```

### Option A — Docker (fully reproducible)

```bash
docker build -t petalscope .
docker run --rm -v "${PWD}:/app" petalscope        # PowerShell
# Git Bash: MSYS_NO_PATHCONV=1 docker run --rm -v "$(pwd -W):/app" petalscope
```

This regenerates all 8 figures and re-executes both notebooks in place.

### Option B — local install

```bash
python -m pip install -e ".[notebooks,dev]"

# run the pipelines (figures land in reports/figures/)
python -m petalscope.eda
python -m petalscope.classifier

# or via the installed console scripts
petalscope-eda
petalscope-classify
```

### Run the checks

```bash
ruff check .
pytest
```

## 🧪 Testing

The `tests/` suite pins the facts the narrative relies on — so the write-up can
never silently drift from the data. It asserts the dataset shape and ordering,
zero missing values, the single known duplicate row, the exact per-species IQR
outlier counts (8 / 1 / 4), the petal correlation (> 0.95), and that a
petals-only model stays within ~1 point of the full model. A smoke test renders
the full figure set to a temp directory.

## 🛠️ Tech stack

`pandas` · `numpy` · `scipy` · `seaborn` / `matplotlib` · `scikit-learn` ·
`jupytext` + `nbconvert` · `pytest` · `ruff` · Docker · GitHub Actions

## ⚠️ Note for Windows + Smart App Control users

If your machine runs **Windows Smart App Control in Enforce mode**, freshly
pip-installed compiled wheels (e.g. `pandas`, `matplotlib`) may be blocked at
import with *"An Application Control policy has blocked this file."* This is an
OS policy, not a code issue — use the **Docker** path above (it runs in Linux
and is unaffected), or use a signed distribution such as Anaconda.

## 📄 License

[MIT](LICENSE) © Syed Abdul Munim UL Hasan
