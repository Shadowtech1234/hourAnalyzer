import numpy as np


BASELINE_COUNTS = (
    "num_commits",
    "active_commit_days",
    "lines_of_code",
    "num_source_files",
    "project_span_days",
    "lines_deleted_total",
    "num_image_files",
    "readme_word_count",
    "lines_added_total",
)
BASELINE_NUMERIC = BASELINE_COUNTS + ("pct_code_in_first_commit",)
BASELINE_CATEGORIES = ("project_category", "framework")
NON_FEATURE_COLUMNS = {"project_id", "hours_spent", "log_hours", "hours_bucket"}


def prepare_features(data, numeric_columns, category_columns, log_columns):
    """Apply row-by-row transformations before fitting fold-specific preprocessing."""
    columns = [*numeric_columns, *category_columns]
    blocked = NON_FEATURE_COLUMNS.intersection(columns)
    if blocked:
        raise ValueError(f"Cannot use these columns as features: {', '.join(sorted(blocked))}")
    if len(columns) != len(set(columns)):
        raise ValueError("List each feature only once, including the baseline features.")

    inputs = data.loc[:, columns].copy()
    for column in log_columns:
        inputs[column] = np.log1p(inputs[column])
    for column in category_columns:
        inputs[column] = inputs[column].astype("string").fillna("missing").astype(object)
    return inputs
