# Hour Detective

This model predicts Hack Club project development hours using histogram
gradient boosting with 7 leaves and 100 boosting rounds. It uses eight
log-transformed features from commit history, source code, images, and
the README. Mean local RMSLE was 0.72016 across three five-fold shuffles.

## Run locally

Use Python 3.13 with NumPy, pandas, and scikit-learn. Place the supplied
`train.csv` and `test.csv` in the repository root, then run `python predict.py`.
The script writes `predictions.csv` with `project_id` and `hours_spent`.