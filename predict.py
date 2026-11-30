from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data_dir = Path.cwd()
practice_dir = data_dir / "local_test"
# Use the notebook's practice split if no test file was supplied here.
if (
    not (data_dir / "test.csv").exists()
    and (practice_dir / "train.csv").is_file()
    and (practice_dir / "test.csv").is_file()
):
    data_dir = practice_dir
    print("Using the notebook's practice data in local_test.")

train = pd.read_csv(data_dir / "train.csv")
test = pd.read_csv(data_dir / "test.csv", dtype={"project_id": str})

feature_cols = ["num_commits", "active_commit_days", "lines_of_code"]

X_train = train[feature_cols].copy()
X_test = test[feature_cols].copy()

X_train["lines_of_code"] = np.log1p(X_train["lines_of_code"])
X_test["lines_of_code"] = np.log1p(X_test["lines_of_code"])

y_train = train["hours_spent"]

ridge = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    Ridge(),
)
ridge.fit(X_train, np.log1p(y_train))

hours = np.expm1(ridge.predict(X_test)).clip(min=0)

predictions = pd.DataFrame({
    "project_id": test["project_id"],
    "hours_spent": hours,
})
predictions.to_csv(data_dir / "predictions.csv", index=False)
