from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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

X_train = np.log1p(train[features])
X_test = np.log1p(test[features])

model = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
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