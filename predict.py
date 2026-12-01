from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits


COUNT_COLUMNS = [
    "num_commits",
    "active_commit_days",
    "lines_of_code",
    "num_source_files",
    "project_span_days",
    "lines_deleted_total",
    "num_image_files",
    "readme_word_count",
    "lines_added_total",
]
NUMERIC_COLUMNS = COUNT_COLUMNS + ["pct_code_in_first_commit"]
CATEGORY_COLUMNS = ["project_category", "framework", "primary_language"]


def prepare_inputs(data):
    inputs = data.loc[:, NUMERIC_COLUMNS + CATEGORY_COLUMNS].copy()
    for column in COUNT_COLUMNS:
        inputs[column] = np.log1p(inputs[column])
    for column in CATEGORY_COLUMNS:
        inputs[column] = inputs[column].astype("string").fillna("missing").astype(object)
    return inputs


def predict_hours(train, test):
    X_train = prepare_inputs(train)
    X_test = prepare_inputs(test)
    train_log_hours = np.log1p(train["hours_spent"].to_numpy(dtype=float))

    preprocessing = ColumnTransformer([
        (
            "numeric",
            make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
            NUMERIC_COLUMNS,
        ),
        (
            "category",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            CATEGORY_COLUMNS,
        ),
    ])
    hist_model = make_pipeline(
        preprocessing,
        HistGradientBoostingRegressor(
            max_iter=100,
            max_leaf_nodes=7,
            early_stopping=False,
            random_state=42,
        ),
    )
    cat_model = CatBoostRegressor(
        iterations=300,
        depth=5,
        learning_rate=0.05,
        loss_function="RMSE",
        cat_features=CATEGORY_COLUMNS,
        random_seed=42,
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
    )

    with threadpool_limits(limits=4, user_api="openmp"):
        hist_model.fit(X_train, train_log_hours)
        hist_log_hours = hist_model.predict(X_test)

    cat_model.fit(X_train, train_log_hours)
    cat_log_hours = cat_model.predict(X_test, thread_count=4)
    return np.expm1((hist_log_hours + cat_log_hours) / 2).clip(min=0)


def main():
    data_dir = Path(__file__).resolve().parent
    practice_dir = data_dir / "local_test"
    if (
        not (data_dir / "test.csv").exists()
        and (practice_dir / "train.csv").is_file()
        and (practice_dir / "test.csv").is_file()
    ):
        data_dir = practice_dir
        print("Using the notebook's practice data in local_test.")

    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv", dtype={"project_id": str})
    hours = predict_hours(train, test)
    if not np.isfinite(hours).all():
        raise ValueError("The model produced non-finite predictions.")

    predictions = pd.DataFrame({"project_id": test["project_id"], "hours_spent": hours})
    predictions.to_csv(data_dir / "predictions.csv", index=False)


if __name__ == "__main__":
    main()
