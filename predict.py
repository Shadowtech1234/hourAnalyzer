from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from xgboost import XGBRegressor


# Feature approach adapted from https://github.com/jam06452/Haggle_Week1
CATEGORIES = [
    "commit_cadence", "primary_language", "framework",
    "hosting_type", "project_category",
]
ORDINALS = {
    "author_prior_projects": {"0": 0, "1-2": 1, "3-5": 2, "6+": 3},
    "author_account_age_years": {"<1": 0, "1-2": 1, "3-5": 2, "6+": 3},
}
LABELS_AND_ID = ["project_id", "hours_spent", "log_hours", "hours_bucket"]
LOG_FEATURES = {
    "l_loc": "lines_of_code",
    "l_add": "lines_added_total",
    "l_commits": "num_commits",
    "l_span": "project_span_days",
    "l_days": "active_commit_days",
    "l_assets_mb": "asset_size_mb",
    "l_desc": "description_word_count",
}
GROUP_STATS = ["l_loc", "l_days", "l_commits", "num_source_files", "l_span", "l_add"]
MODEL_SEEDS = (42, 777, 2024)


def prepare_base_features(data, raw_columns):
    features = data.loc[:, raw_columns].copy()

    for column in raw_columns:
        values = features[column].astype("string")
        if column in CATEGORIES:
            features[column] = values.fillna("NA").astype(object)
        elif column in ORDINALS:
            features[column] = values.map(ORDINALS[column]).astype(float)
        else:
            values = values.replace({"True": "1", "False": "0"})
            features[column] = pd.to_numeric(values, errors="coerce").astype(float)

    for column, source in LOG_FEATURES.items():
        features[column] = np.log1p(features[source].clip(lower=0))

    days = features["active_commit_days"].clip(lower=1)
    added = features["lines_added_total"]
    commits = features["num_commits"]
    asset_columns = [
        "num_image_files", "num_audio_files", "num_3d_model_files", "num_font_files",
    ]

    return features.assign(
        loc_per_day=added / days,
        commits_per_day=commits / days,
        span_per_day=features["active_commit_days"] / (features["project_span_days"] + 1),
        added_per_commit=added / commits.clip(lower=1),
        max_share=features["max_lines_in_one_commit"] / added.clip(lower=1),
        assets=features[asset_columns].sum(axis=1, min_count=len(asset_columns)),
        readme_density=features["readme_word_count"] / (features["readme_num_headings"] + 1),
    ).replace([np.inf, -np.inf], np.nan)


def add_relative_features(train_base, test_base):
    """Measure each project against medians from the training rows."""
    train_features = train_base.copy()
    test_features = test_base.copy()
    overall = train_base[GROUP_STATS].median()

    for group in ("project_category", "primary_language"):
        group_medians = train_base.groupby(group)[GROUP_STATS].median()
        for column in GROUP_STATS:
            name = f"{column}_rel_{group}"
            medians = group_medians[column]
            train_typical = train_base[group].map(medians).fillna(overall[column])
            test_typical = test_base[group].map(medians).fillna(overall[column])
            train_features[name] = train_base[column] - train_typical
            test_features[name] = test_base[column] - test_typical

    return train_features, test_features


def add_activity_features(base):
    source = (base["num_source_files"] * base["avg_file_length"]).round().fillna(0)
    added = base["lines_added_total"]
    churn = added + base["lines_deleted_total"]
    commits = base["num_commits"]
    days = base["active_commit_days"].replace(0, np.nan)
    authors = base["num_commit_authors"].replace(0, np.nan)
    typical_churn = base["median_lines_per_commit"] * commits

    return base.assign(
        source_lines=source,
        comment_lines=(source * base["comment_line_ratio"]).round(),
        primary_lines=(source * base["pct_primary_language"]).round(),
        small_file_lines=source / (1 + base["num_directories"]),
        tracked_retention=np.log1p(source) - np.log1p(added),
        post_bulk_churn=(churn - base["max_lines_in_one_commit"]).clip(lower=0),
        post_first_additions=(added * (1 - base["pct_code_in_first_commit"])).clip(lower=0),
        weekend_count=(commits * base["pct_commits_weekend"]).round(),
        late_count=(commits * base["pct_commits_late_night"]).round(),
        descriptive_count=(commits * (1 - base["pct_generic_commit_msgs"])).round(),
        source_churn=churn / (source + 100),
        typical_churn=typical_churn,
        typical_churn_ratio=typical_churn / (100 + churn),
        churn_per_author=churn / authors,
        days_per_author=base["active_commit_days"] / authors,
        non_merge_commits=(commits - base["num_merge_commits"]).clip(lower=0),
        repo_age_per_day=(base["project_span_days"] + 1) / days,
        assets_per_file=base["assets"] / (1 + base["num_source_files"]),
        tracked_code_per_day=source / days,
    ).replace([np.inf, -np.inf], np.nan)


def predict_xgboost(train_features, log_hours, test_features, *, depth, seeds):
    train_encoded = train_features.copy()
    test_encoded = test_features.copy()
    for column in CATEGORIES:
        train_encoded[column] = train_encoded[column].astype("category")
        test_encoded[column] = test_encoded[column].astype(train_encoded[column].dtype)

    predictions = []
    for seed in seeds:
        model = XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            enable_categorical=True,
            n_estimators=450,
            max_depth=depth,
            learning_rate=0.035,
            min_child_weight=8,
            subsample=0.85,
            colsample_bytree=0.8,
            reg_lambda=8,
            n_jobs=4,
            random_state=seed,
        )
        model.fit(train_encoded, log_hours)
        predictions.append(model.predict(test_encoded))

    return np.mean(predictions, axis=0)


def predict_catboost(train_features, log_hours, test_features):
    predictions = []
    for seed in MODEL_SEEDS:
        model = CatBoostRegressor(
            iterations=550,
            depth=5,
            learning_rate=0.035,
            l2_leaf_reg=8,
            loss_function="RMSE",
            cat_features=CATEGORIES,
            random_seed=seed,
            thread_count=4,
            verbose=False,
            allow_writing_files=False,
        )
        model.fit(train_features, log_hours)
        predictions.append(model.predict(test_features))

    return np.mean(predictions, axis=0)


def predict_hours(train, test):
    """Fit the notebook's Trees + activity blend and return predictions in hours."""
    raw_columns = train.columns.drop(LABELS_AND_ID, errors="ignore").tolist()
    log_hours = np.log1p(train["hours_spent"].to_numpy(dtype=float))
    train_base = prepare_base_features(train, raw_columns)
    test_base = prepare_base_features(test, raw_columns)
    train_rich, test_rich = add_relative_features(train_base, test_base)

    xgb = predict_xgboost(train_rich, log_hours, test_rich, depth=4, seeds=MODEL_SEEDS)
    cat = predict_catboost(train_rich, log_hours, test_rich)
    activity = predict_xgboost(
        add_activity_features(train_base),
        log_hours,
        add_activity_features(test_base),
        depth=3,
        seeds=(42,),
    )

    tree_blend = (0.2592 * xgb + 0.164 * cat) / (0.2592 + 0.164)
    blended_log_hours = 0.85 * tree_blend + 0.15 * activity
    return np.expm1(blended_log_hours).clip(0.1, 140.7)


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
    output_path = data_dir / "predictions.csv"
    predictions.to_csv(output_path, index=False)
    print(f"Wrote {len(predictions)} predictions to {output_path}")


if __name__ == "__main__":
    main()
