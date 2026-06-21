# %% [markdown]
# # PetalScope — Closing the Loop with a Classifier
#
# The EDA concluded that **petal dimensions carry almost all of the class
# signal**. This notebook turns that observation into a *measured* result:
#
# 1. Cross-validated accuracy for three simple classifiers.
# 2. A **petals-only vs. all-features** comparison — how little do the sepals add?
# 3. An out-of-fold **confusion matrix** — where do the errors land?
# 4. A 2D **decision boundary** on the two petal features.

# %%
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from petalscope import classifier, load_iris
from petalscope.config import (
    FEATURES,
    PETAL_FEATURES,
    RANDOM_STATE,
    set_style,
)

set_style()
df = load_iris()

# %% [markdown]
# ## 1–2. Cross-validated accuracy: all features vs. petals only
#
# Stratified 5-fold CV, every model scored on the full 4-feature set and on the
# 2 petal features alone.

# %%
results = classifier.evaluate_models(df)
results.round(4)

# %%
_ = classifier.plot_cv_comparison(results)

# %% [markdown]
# **Petals carry essentially all of the signal.** Dropping the two sepal
# features changes Logistic Regression and Decision Tree accuracy by *nothing*
# (95.3% → 95.3%) and costs k-NN just ~1.3 points (97.3% → 96.0%).

# %% [markdown]
# ## 3. Out-of-fold confusion matrix
#
# Using `cross_val_predict`, every sample is predicted while held out — the
# matrix reflects honest generalization. We inspect the strongest model.

# %%
best = results.loc[results["cv_accuracy_mean"].idxmax()]
best_features = FEATURES if best["feature_set"] == "All 4 features" else PETAL_FEATURES
cm = classifier.confusion_and_report(
    df,
    classifier.build_models()[best["model"]],
    best_features,
    f"{best['model']} — {best['feature_set']}",
)

# %% [markdown]
# **`setosa` is never misclassified** (precision = recall = 1.000). Every error
# is `versicolor` ↔ `virginica` — 3 `virginica` read as `versicolor` and 1 the
# other way, 4 errors in 150.

# %% [markdown]
# ## 4. Decision boundary on the petal features
#
# A linear (logistic) boundary on `petal_length` × `petal_width` makes the
# separability visual.

# %%
_ = classifier.plot_decision_boundary(
    df,
    make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
)

# %% [markdown]
# ## Findings
#
# - All three classifiers are strong; the best is **k-NN (k=5) on all features
#   at 97.3% CV accuracy**.
# - **Petals carry the signal**: a petals-only model is within ~1 point of the
#   full model; Logistic Regression and the Decision Tree are *identical* with or
#   without sepals.
# - **`setosa` is never misclassified**; all error is `versicolor` ↔ `virginica`,
#   exactly the overlap the EDA's pairplot showed.
# - The decision boundary places `setosa` in a cleanly separated region, with the
#   handful of errors living on the `versicolor`/`virginica` frontier.
