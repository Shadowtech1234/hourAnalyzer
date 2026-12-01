from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

data_dir = Path.cwd()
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

features = [
    "num_commits",
    "active_commit_days",
    "lines_of_code",
    "num_source_files",
    "project_span_days",
    "lines_deleted_total",
    "num_image_files",
    "readme_word_count",
]


def prepare_inputs(data):
    inputs = np.log1p(data[features])
    inputs["project_category"] = (
        data["project_category"].astype("string").fillna("missing")
    )
    return inputs


X_train = prepare_inputs(train)
X_test = prepare_inputs(test)

preprocessing = ColumnTransformer(
    [
        (
            "numeric",
            make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
            features,
        ),
        (
            "category",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ["project_category"],
        ),
    ]
)

model = make_pipeline(
    preprocessing,
    HistGradientBoostingRegressor(
        max_iter=100,
        max_leaf_nodes=7,
        early_stopping=False,
        random_state=42,
    ),
)
model.fit(X_train, np.log1p(train["hours_spent"]))

predictions = pd.DataFrame({
    "project_id": test["project_id"],
    "hours_spent": np.expm1(model.predict(X_test)).clip(min=0),
})
predictions.to_csv(data_dir / "predictions.csv", index=False)
