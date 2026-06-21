# %% [markdown]
# # PetalScope — Exploratory Data Analysis
#
# A polished, end-to-end EDA of Fisher's classic **Iris** dataset (150 flowers,
# 3 species, 4 morphological measurements). The goal is not just *load → plot*
# but the kind of analysis a stakeholder could act on: data-quality auditing,
# outlier detection computed *within* each class, and findings where **every
# claim is verified against computed output**.
#
# The implementation lives in the installable `petalscope` package; this
# notebook narrates it and renders the figures inline.

# %%
from petalscope import eda, load_iris
from petalscope.config import set_style

set_style()
df = load_iris()
df.head()

# %% [markdown]
# ## 1. Load & inspect
#
# `species` is an **ordered categorical** (`setosa → versicolor → virginica`) so
# every table and plot is consistently ordered. Below: shape, dtypes, overall
# `describe()`, and — more usefully — `describe()` broken out **by species**.

# %%
eda.inspect(df)

# %% [markdown]
# The per-species summaries already tell the story: `setosa` has tiny petals
# (mean length ≈ 1.46 cm) that barely overlap the other two species.

# %% [markdown]
# ## 2. Data-quality checks
#
# Before trusting any statistic, confirm the data is clean: missing values, the
# **actual** duplicate row(s) (printed, not just counted), and class balance.

# %%
quality = eda.data_quality(df)

# %% [markdown]
# Findings: **0 missing values**, classes **perfectly balanced (50 each)**, and
# **exactly one duplicate** — a `virginica` row (`5.8, 2.7, 5.1, 1.9`) that
# appears twice. Since measurements are recorded to one decimal, an identical
# repeat is plausibly two similar flowers rather than an error, so we flag but
# keep it.

# %% [markdown]
# ## 3. Outlier detection — per feature, per species
#
# We apply the Tukey **1.5×IQR** rule *within each species*. A global IQR mixes
# three distributions and hides outliers that only stand out relative to their
# own class.

# %%
outliers = eda.report_outliers(df)

# %% [markdown]
# Outliers are uncommon (**13** total) and most concentrated in `setosa` (**8**)
# — counter-intuitively *because* its measurements are so tightly clustered that
# small deviations clear the narrow IQR fence. `virginica` has **4** (mostly
# `sepal_width`), `versicolor` just **1**.

# %% [markdown]
# ## 4. Visualizations
#
# Five figures, one consistent palette. Each renders inline and is saved to
# `reports/figures/`. `hue` is bound explicitly whenever we color by species, so
# seaborn never emits the `palette`-without-`hue` warning.

# %% [markdown]
# ### 4.1 Pairplot — every feature vs. every other, KDE on the diagonal

# %%
_ = eda.plot_pairplot(df)

# %% [markdown]
# ### 4.2 Histograms — per feature, split by species with KDE overlay

# %%
_ = eda.plot_histograms(df)

# %% [markdown]
# ### 4.3 Boxplots — by species, with jittered raw data on top

# %%
_ = eda.plot_boxplots(df)

# %% [markdown]
# ### 4.4 Correlation heatmap — all four numeric features

# %%
_ = eda.plot_correlation_heatmap(df)

# %% [markdown]
# ### 4.5 Violin plots — distribution shape, not just quartiles

# %%
_ = eda.plot_violins(df)

# %% [markdown]
# ## 5. Key findings
#
# *(Every number below is quoted from the output above.)*
#
# - **Data quality.** 0 missing values; classes balanced 50/50/50; exactly 1
#   duplicate `virginica` row — flagged, not dropped.
# - **Outliers.** 13 total, concentrated in `setosa` (8) due to its tight
#   clustering; `virginica` 4, `versicolor` 1. The per-species rule is what makes
#   these visible — globally they sit inside the pooled spread.
# - **Separability & correlations.** `petal_length` and `petal_width` are very
#   strongly correlated (**r ≈ 0.96**) and most cleanly separate the species —
#   `setosa` is linearly separable on petals alone. `sepal_width` is *negatively*
#   correlated with the other features overall, a Simpson's-paradox artifact of
#   pooling three classes (within each species the relationship is positive).
# - **Takeaway.** Petal dimensions carry almost all of the class signal — the
#   hypothesis tested quantitatively in
#   [`02_classification`](02_classification.ipynb).
