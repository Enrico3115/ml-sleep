"""Reusable preprocessing and model-screening helpers for fatigue regression."""

# Import standard libraries
from __future__ import annotations
from collections.abc import Iterable, Sequence
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge
from sklearn.model_selection import RandomizedSearchCV, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler)
from sklearn.svm import LinearSVR
from sklearn.tree import DecisionTreeRegressor

# Constants
TARGET_MIN = 1.0
TARGET_MAX = 10.0
CHRONOTYPE_ORDER = ["Morning Lark", "Intermediate", "Night Owl"]
SHIFT_WORKER_LABEL = "Healthcare / Shift Worker"

def identity_target(target):
    """Leave the target unchanged during model fitting."""
    return target


def clip_target(prediction):
    """Clip predictions to the valid fatigue score range."""
    return np.clip(prediction, TARGET_MIN, TARGET_MAX)


def make_preprocessor(
    X: pd.DataFrame,
    *,
    chronotype_encoding: str = "onehot",
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Build a preprocessing transformer from the columns present in ``X``.

    Numeric columns with more than two observed values are imputed by their
    median and optionally standardized. Binary numeric columns are imputed by
    their most frequent value. Categorical columns are imputed and one-hot
    encoded; ``chronotype`` can instead use its known ordinal order.
    """
    if chronotype_encoding not in {"onehot", "ordinal"}:
        raise ValueError("chronotype_encoding must be 'onehot' or 'ordinal'.")

    numeric = X.select_dtypes(include="number")
    continuous = [
        column for column in numeric
        if numeric[column].nunique(dropna=True) > 2
    ]
    binary = [
        column for column in numeric
        if numeric[column].nunique(dropna=True) == 2
    ]
    categorical = X.select_dtypes(exclude="number").columns.tolist()
    chronotype = ["chronotype"] if "chronotype" in categorical else []
    other_categorical = [
        column for column in categorical if column not in chronotype
    ]

    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    transformers = []
    if continuous:
        transformers.append(("continuous", Pipeline(numeric_steps), continuous))
    if binary:
        transformers.append((
            "binary", SimpleImputer(strategy="most_frequent"), binary
        ))
    if chronotype:
        if chronotype_encoding == "ordinal":
            chronotype_transformer = Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OrdinalEncoder(
                    categories=[CHRONOTYPE_ORDER],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                )),
            ])
        else:
            chronotype_transformer = Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ])
        transformers.append(("chronotype", chronotype_transformer, chronotype))
    if other_categorical:
        transformers.append((
            "other_categorical",
            Pipeline([
                ("imputer", SimpleImputer(
                    strategy="constant", fill_value="(missing)"
                )),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]),
            other_categorical,
        ))

    if not transformers:
        raise ValueError("X must contain at least one usable feature.")
    return ColumnTransformer(transformers=transformers, remainder="drop")


def make_model_catalog(random_state: int = 42) -> list[tuple]:
    """Return the baseline and candidate estimators used for quick screening."""
    return [
        ("DummyRegressor", DummyRegressor(strategy="mean"), "One-hot + scaling"),
        ("LinearRegression", LinearRegression(), "One-hot + scaling"),
        ("Ridge", Ridge(alpha=1.0), "One-hot + scaling"),
        ("ElasticNet", ElasticNet(alpha=1.0, l1_ratio=0.5, max_iter=10000),
         "One-hot + scaling"),
        ("KNeighborsRegressor", KNeighborsRegressor(n_neighbors=5),
         "One-hot + scaling"),
        ("LinearSVR", LinearSVR(max_iter=10000, random_state=random_state),
         "One-hot + scaling"),
        ("DecisionTreeRegressor", DecisionTreeRegressor(random_state=random_state),
         "One-hot without scaling"),
        ("RandomForestRegressor", RandomForestRegressor(
            n_estimators=200, random_state=random_state, n_jobs=1
        ), "One-hot without scaling"),
        ("ExtraTreesRegressor", ExtraTreesRegressor(
            n_estimators=200, random_state=random_state, n_jobs=1
        ), "One-hot without scaling"),
        ("GradientBoostingRegressor", GradientBoostingRegressor(
            random_state=random_state
        ), "One-hot without scaling"),
    ]


def make_preprocessor_catalog(X: pd.DataFrame) -> dict[str, ColumnTransformer]:
    """Return the preprocessing variants used in model screening."""
    return {
        "One-hot + scaling": make_preprocessor(
            X, chronotype_encoding="onehot", scale_numeric=True
        ),
        "Ordinal + scaling": make_preprocessor(
            X, chronotype_encoding="ordinal", scale_numeric=True
        ),
        "One-hot without scaling": make_preprocessor(
            X, chronotype_encoding="onehot", scale_numeric=False
        ),
        "Ordinal without scaling": make_preprocessor(
            X, chronotype_encoding="ordinal", scale_numeric=False
        ),
    }


def make_fine_tuning_search(
    X: pd.DataFrame,
    *,
    n_iter: int = 30,
    cv: int = 5,
    random_state: int = 42,
    n_jobs: int = -1,
) -> RandomizedSearchCV:
    """Build a randomized search over the leading regression candidates."""
    scaled_preprocessor = make_preprocessor(X)
    unscaled_preprocessor = make_preprocessor(X, scale_numeric=False)

    pipeline = Pipeline([
        ("preprocessor", "passthrough"),
        ("regressor", Ridge(random_state=random_state)),
    ])
    estimator = TransformedTargetRegressor(
        regressor=pipeline,
        func=identity_target,
        inverse_func=clip_target,
        check_inverse=False,
    )

    param_distributions = [
        {
            "regressor__preprocessor": [scaled_preprocessor],
            "regressor__regressor": [LinearRegression()],
            "regressor__regressor__fit_intercept": [True, False],
            "regressor__regressor__positive": [True, False],
        },
        {
            "regressor__preprocessor": [scaled_preprocessor],
            "regressor__regressor": [Ridge(random_state=random_state)],
            "regressor__regressor__alpha": loguniform(1e-3, 1e3),
        },
        {
            "regressor__preprocessor": [unscaled_preprocessor],
            "regressor__regressor": [
                GradientBoostingRegressor(random_state=random_state)
            ],
            "regressor__regressor__n_estimators": randint(100, 500),
            "regressor__regressor__learning_rate": loguniform(0.01, 0.3),
            "regressor__regressor__max_depth": randint(3, 8),
            "regressor__regressor__subsample": uniform(0.6, 0.4),
            "regressor__regressor__min_samples_leaf": randint(1, 20),
        },
    ]

    return RandomizedSearchCV(
        estimator=estimator,
        param_distributions=param_distributions,
        n_iter=n_iter,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=n_jobs,
        random_state=random_state,
    )


def summarize_fine_tuning_search(search: RandomizedSearchCV) -> pd.DataFrame:
    """Return the best cross-validation RMSE found for each model family."""
    results = pd.DataFrame(search.cv_results_)
    results["model_name"] = results[
        "param_regressor__regressor"
    ].apply(lambda model: model.__class__.__name__)
    results["rmse"] = -results["mean_test_score"]
    return (
        results.groupby("model_name")["rmse"]
        .min()
        .sort_values()
        .reset_index()
    )


def build_pipeline(
    estimator,
    preprocessor,
    *,
    clip_predictions: bool = False,
) -> Pipeline | TransformedTargetRegressor:
    """Combine a regressor and preprocessor into a reusable estimator."""
    pipeline = Pipeline([
        ("preprocessing", clone(preprocessor)),
        ("regressor", clone(estimator)),
    ])
    if not clip_predictions:
        return pipeline
    return TransformedTargetRegressor(
        regressor=pipeline,
        func=identity_target,
        inverse_func=clip_target,
        check_inverse=False,
    )


def summarize_cv_results(fold_results: pd.DataFrame) -> pd.DataFrame:
    """Aggregate fold-level RMSE and R² scores into a ranked table."""
    return (
        fold_results
        .groupby([column for column in ("variant", "model", "preprocessing")
                 if column in fold_results], as_index=False)
        .agg(
            RMSE_mean=("RMSE", "mean"),
            RMSE_std=("RMSE", "std"),
            RMSE_min=("RMSE", "min"),
            RMSE_max=("RMSE", "max"),
            R2_mean=("R2", "mean"),
            R2_std=("R2", "std"),
        )
        .sort_values("RMSE_mean")
        .reset_index(drop=True)
    )


def run_model_screening(
    X: pd.DataFrame,
    y: pd.Series,
    cv_splits: Sequence[tuple],
    *,
    model_catalog: Iterable[tuple] | None = None,
    preprocessors: dict[str, ColumnTransformer] | None = None,
    variant: str | None = None,
    clip_predictions: bool = False,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Evaluate each estimator/preprocessor pair on identical CV folds.

    Each catalog item is ``(model_name, estimator, preprocessing_name)``.
    Clipping is applied to predictions by wrapping the complete pipeline in a
    ``TransformedTargetRegressor`` with an identity target transform.
    """
    catalog = list(model_catalog or make_model_catalog())
    preprocessors = preprocessors or make_preprocessor_catalog(X)
    result_frames = []

    for model_name, estimator, preprocessing_name in catalog:
        if preprocessing_name not in preprocessors:
            raise KeyError(f"No preprocessor named {preprocessing_name!r}.")
        model = build_pipeline(
            estimator,
            preprocessors[preprocessing_name],
            clip_predictions=clip_predictions,
        )

        scores = cross_validate(
            model,
            X,
            y,
            cv=cv_splits,
            scoring={
                "rmse": "neg_root_mean_squared_error",
                "r2": "r2",
            },
            return_train_score=False,
            n_jobs=n_jobs,
        )
        frame = pd.DataFrame({
            "model": model_name,
            "preprocessing": preprocessing_name,
            "fold": range(1, len(cv_splits) + 1),
            "RMSE": -scores["test_rmse"],
            "R2": scores["test_r2"],
        })
        if variant is not None:
            frame.insert(0, "variant", variant)
        result_frames.append(frame)

    return pd.concat(result_frames, ignore_index=True)


def inspect_iqr_outliers(
    X: pd.DataFrame, *, multiplier: float = 1.5
) -> tuple[pd.DataFrame, pd.Series]:
    """Summarize IQR outliers in continuous numeric predictors."""
    numeric = X.select_dtypes(include="number")
    continuous = [
        column for column in numeric
        if numeric[column].nunique(dropna=True) > 2
    ]
    values = numeric[continuous]
    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    spread = q3 - q1
    outlier_flags = values.lt(q1 - multiplier * spread) | values.gt(
        q3 + multiplier * spread
    )
    summary = pd.DataFrame({
        "lower_bound": q1 - multiplier * spread,
        "upper_bound": q3 + multiplier * spread,
        "outlier_count": outlier_flags.sum(),
        "outlier_percent": 100 * outlier_flags.mean(),
    }).sort_values("outlier_count", ascending=False)
    return summary, outlier_flags.sum(axis=1)


def collect_oof_predictions(
    X: pd.DataFrame,
    y: pd.Series,
    cv_splits: Sequence[tuple],
    configurations: Sequence[tuple],
    preprocessors: dict[str, ColumnTransformer],
    *,
    clip_predictions: bool = False,
) -> pd.DataFrame:
    """Generate out-of-fold predictions for model configurations."""
    frames = []
    for model_name, estimator, preprocessing_name in configurations:
        predictions = np.full(len(y), np.nan, dtype=float)
        for train_idx, valid_idx in cv_splits:
            pipeline = build_pipeline(
                estimator,
                preprocessors[preprocessing_name],
                clip_predictions=clip_predictions,
            )
            pipeline.fit(X.iloc[train_idx], y.iloc[train_idx])
            fold_predictions = pipeline.predict(X.iloc[valid_idx])
            predictions[valid_idx] = fold_predictions
        if np.isnan(predictions).any():
            raise ValueError(
                f"OOF predictions are incomplete for {model_name} / "
                f"{preprocessing_name}. Check the CV splits."
            )
        frame = pd.DataFrame({
            "row_id": X.index,
            "model": model_name,
            "preprocessing": preprocessing_name,
            "actual": np.asarray(y),
            "predicted": predictions,
        })
        frame["residual"] = frame["actual"] - frame["predicted"]
        frame["absolute_error"] = frame["residual"].abs()
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def permutation_importance_by_fold(
    X: pd.DataFrame,
    y: pd.Series,
    cv_splits: Sequence[tuple],
    estimator,
    preprocessor,
    *,
    n_repeats: int = 10,
    random_state: int = 42,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Measure permutation importance on each validation fold."""
    rows = []
    for fold, (train_idx, valid_idx) in enumerate(cv_splits, start=1):
        pipeline = build_pipeline(estimator, preprocessor)
        pipeline.fit(X.iloc[train_idx], y.iloc[train_idx])
        result = permutation_importance(
            pipeline,
            X.iloc[valid_idx],
            y.iloc[valid_idx],
            scoring="neg_root_mean_squared_error",
            n_repeats=n_repeats,
            random_state=random_state + fold,
            n_jobs=n_jobs,
        )
        rows.extend({
            "fold": fold,
            "feature": feature,
            "importance": mean,
            "permutation_std": std,
        } for feature, mean, std in zip(
            X.columns, result.importances_mean, result.importances_std
        ))
    return pd.DataFrame(rows)


def plot_oof_residuals(top_models, oof_predictions, ncols=2, row_height=5):
    n_models = len(top_models)
    if n_models == 0:
        raise ValueError("top_models não pode estar vazio.")

    nrows = int(np.ceil(n_models / ncols))
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(14, row_height * nrows),
        squeeze=False,
    )

    for ax, (_, row) in zip(axes.flat, top_models.iterrows()):
        predictions = oof_predictions.loc[
            (oof_predictions["model"] == row["model"])
            & (oof_predictions["preprocessing"] == row["preprocessing"])
        ]

        ax.scatter(predictions["predicted"], predictions["residual"], alpha=0.5)
        ax.axhline(0, color="red", linestyle="--", linewidth=1)
        ax.set_title(f"{row['model']}\n{row['preprocessing']}")
        ax.set_xlabel("Predicted fatigue")
        ax.set_ylabel("Residual (actual − predicted)")
        ax.grid(alpha=0.2)

    for ax in axes.flat[n_models:]:
        ax.set_visible(False)

    fig.tight_layout()
    plt.show()
    return fig, axes