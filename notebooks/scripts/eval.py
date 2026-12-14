from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import (
    mean_absolute_error,
    r2_score
)
from sklearn.model_selection import KFold, cross_validate


def evaluate_model(
        model,
        X_train,
        y_train,
        X_test,
        y_test,
        cv=5,
        random_state=42
) -> tuple[BaseEstimator, dict[str, float]]:
    """
    Cross-validates the model on the training set, then fits it on all of
    X_train and scores it on the held-out test set.
    Returns the fitted model and a dict of metrics.

    cv=None skips cross-validation: plain fit on X_train, score on X_test.
    """
    metrics = {}

    if cv is not None:
        kf = KFold(
            n_splits=cv,
            shuffle=True,
            random_state=random_state
        )

        scores = cross_validate(
            model,
            X_train,
            y_train,
            cv=kf,
            scoring=["r2", "neg_mean_absolute_error"],
            return_train_score=True
        )

        metrics.update({
            "CV Train R2": scores["train_r2"].mean() * 100,
            "CV Train MAE": -scores["train_neg_mean_absolute_error"].mean(),
            "CV R2": scores["test_r2"].mean() * 100,
            "CV MAE": -scores["test_neg_mean_absolute_error"].mean(),
        })

    model.fit(X_train, y_train)

    y_train_pred = model.predict(X_train)
    y_pred = model.predict(X_test)

    metrics.update({
        "Train R2": r2_score(y_train, y_train_pred) * 100,
        "Train MAE": mean_absolute_error(y_train, y_train_pred),
        "Test R2": r2_score(y_test, y_pred) * 100,
        "Test MAE": mean_absolute_error(y_test, y_pred)
    })

    return model, metrics


def compare_k_folds(model, X, y, k_range=range(5, 20), random_state=42) -> pd.DataFrame:
    """
    Runs cross-validation for each number of folds in k_range.
    Returns a DataFrame with the mean R2 and MAE for each k.
    """
    rows = []

    for k in k_range:
        kf = KFold(n_splits=k, shuffle=True, random_state=random_state)

        scores = cross_validate(
            clone(model),
            X,
            y,
            cv=kf,
            scoring=["r2", "neg_mean_absolute_error"]
        )

        rows.append({
            "k": k,
            "r2": scores["test_r2"].mean() * 100,
            "mae": -scores["test_neg_mean_absolute_error"].mean()
        })

    return pd.DataFrame(rows)


def plot_k_folds(df_scores) -> go.Figure:
    """
    Plots R2 and MAE against the number of folds from compare_k_folds.
    """
    fig = px.line(
        df_scores.melt(id_vars="k", var_name="metric"),
        x="k",
        y="value",
        facet_row="metric",
        markers=True,
        title="CV Score vs. Number of Folds"
    )
    fig.update_yaxes(matches=None)

    return fig


def log_results(results, name, metrics) -> pd.DataFrame:
    """
    Adds a model's metrics to the running results list and returns it
    as a DataFrame, so every model in the notebook can be compared in one table.
        results = []
        log_results(results, "Base LR", metrics)
    """
    # re-running a cell replaces that model's row instead of duplicating it
    results[:] = [r for r in results if r["Model"] != name]
    results.append({"Model": name, **metrics})

    return pd.DataFrame(results).set_index("Model").round(2)


def plot_coefficients(model, columns, top_n=20, title="Linear Regression Coefficients") -> go.Figure:
    """
    Plots the top_n largest coefficients (by absolute size) of a fitted linear model.
    Blue bars raise the prediction, red bars lower it.
        plot_coefficients(lr, X_train.columns).show()
    """
    coefs = pd.DataFrame(
        list(zip(columns, model.coef_)),
        columns=["feature", "coef"]
    )
    coefs["effect"] = coefs["coef"].gt(0).map({True: "Raises rent", False: "Lowers rent"})

    top = coefs.reindex(coefs["coef"].abs().sort_values(ascending=False).index).head(top_n)

    fig = px.bar(
        top.sort_values("coef"),
        x="coef",
        y="feature",
        color="effect",
        orientation="h",
        color_discrete_map={"Raises rent": "#2a78d6", "Lowers rent": "#e34948"},
        title=f"Top {top_n} {title} (by size)",
        labels={"coef": "Coefficient", "feature": ""},
        height=max(400, top_n * 30)
    )
    fig.update_layout(bargap=0.15, legend_title_text="")
    fig.update_xaxes(zeroline=True, zerolinecolor="gray")

    return fig


# notebooks/data/results, one csv per notebook
RESULTS_DIR = Path(__file__).resolve().parents[1] / "data" / "results"


def save_results(results, name) -> None:
    """
    Saves a notebook's results list so other notebooks can compare against it.
        save_results(results, "04_base_model")
    """
    RESULTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame(results).to_csv(RESULTS_DIR / f"{name}.csv", index=False)


def load_results() -> pd.DataFrame:
    """
    Loads every saved results file into one table, indexed by notebook and model.
    """
    frames = [
        pd.read_csv(file).assign(Notebook=file.stem)
        for file in sorted(RESULTS_DIR.glob("*.csv"))
    ]

    return pd.concat(frames).set_index(["Notebook", "Model"]).round(2)
