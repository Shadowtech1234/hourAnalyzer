# Hour Detective

This model predicts Hack Club project development hours using histogram
gradient boosting with a 7-leaf limit and 100 boosting rounds. It uses eight
log-transformed features from commit history, source code, images, and
the README, plus a one-hot encoding of `project_category`.

On the same three five-fold shuffles (seeds 101, 202, and 303), adding
project category lowered mean local RMSLE from **0.72336** to **0.71469**
and improved 14 of 15 folds.

## Run locally

Use Python 3.13 with NumPy, pandas, and scikit-learn. Place the supplied
`train.csv` and `test.csv` in the repository root, then run `python predict.py`.
The script writes `predictions.csv` with `project_id` and `hours_spent`.
