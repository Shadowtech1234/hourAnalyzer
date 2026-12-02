"""Train the Hour Detective tree blend and write Haggle's predictions CSV."""

from pathlib import Path

# packages
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from xgboost import XGBRegressor


# keep labels such as language and framework as categories so the models can split on them
CATEGORIES = [
    "commit_cadence", "primary_language", "framework",
    "hosting_type", "project_category",
]


# encode ordered buckets so larger values represent more experience or an older account
ORDINALS = {
    "author_prior_projects": {"0": 0, "1-2": 1, "3-5": 2, "6+": 3},
    "author_account_age_years": {"<1": 0, "1-2": 1, "3-5": 2, "6+": 3},
}


# use a fixed list of prediction inputs, the project ID and the three label columns stay out
RAW_FEATURE_COLUMNS = [
    "num_commits", "active_commit_days", "project_span_days", "commit_cadence",
    "pct_commits_weekend", "pct_commits_late_night", "lines_added_total",
    "lines_deleted_total", "churn_ratio", "median_lines_per_commit",
    "max_lines_in_one_commit", "pct_code_in_first_commit", "num_commit_authors",
    "avg_commit_msg_length", "pct_generic_commit_msgs", "num_branches",
    "num_merge_commits",
    "lines_of_code", "num_source_files", "num_directories", "max_dir_depth",
    "num_languages", "primary_language", "pct_primary_language", "num_dependencies",
    "framework", "uses_game_engine", "has_tests", "num_test_files", "has_ci_config",
    "has_dockerfile", "has_backend", "has_database", "avg_file_length",
    "comment_line_ratio",
    "num_image_files", "num_audio_files", "num_3d_model_files", "num_font_files",
    "asset_size_mb", "has_custom_art",
    "readme_word_count", "readme_num_headings", "readme_num_images",
    "readme_num_code_blocks", "readme_has_install_instructions", "has_license",
    "has_docs_folder",
    "url_is_live", "hosting_type", "page_weight_kb", "num_js_files_loaded",
    "num_internal_pages", "is_mobile_responsive", "has_custom_domain", "load_time_ms",
    "description_word_count", "project_category", "is_multiplayer", "mentions_ai_api",
    "is_clone_or_tutorial", "stars", "forks", "num_issues", "num_pull_requests",
    "num_releases", "is_forked_from_template", "author_prior_projects",
    "author_account_age_years",
]

# keep the original counts and add log scaled copies for selected features
LOG_FEATURES = {
    "l_loc": "lines_of_code",
    "l_add": "lines_added_total",
    "l_commits": "num_commits",
    "l_span": "project_span_days",
    "l_days": "active_commit_days",
    "l_assets_mb": "asset_size_mb",
    "l_desc": "description_word_count",
}

# compare these size and activity measurements with typical projects in each group
GROUP_STATS = ["l_loc", "l_days", "l_commits", "num_source_files", "l_span", "l_add"]

# average models trained with different random seeds to reduce dependence on one fit
MODEL_SEEDS = (42, 777, 2024)


def prepare_base_features(data):
    features = data.loc[:, RAW_FEATURE_COLUMNS].copy()

    # keep missing categories as a label and leave unavailable numeric values as NaN
    for column in RAW_FEATURE_COLUMNS:
        values = features[column].astype("string")
        if column in CATEGORIES:
            features[column] = values.fillna("NA").astype(object)
        elif column in ORDINALS:
            features[column] = values.map(ORDINALS[column]).astype(float)
        else:
            values = values.replace({"True": "1", "False": "0"})
            features[column] = pd.to_numeric(values, errors="coerce").astype(float)

    # log1p compresses large counts and can still represent a count of zero
    for column, source in LOG_FEATURES.items():
        features[column] = np.log1p(features[source].clip(lower=0))

    days = features["active_commit_days"].clip(lower=1)
    added = features["lines_added_total"]
    commits = features["num_commits"]
    asset_columns = [
        "num_image_files", "num_audio_files", "num_3d_model_files", "num_font_files",
    ]

    # rates describe activity per day or commit and how much content each reademe heading covers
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

    # reuse the training medians for test rows so test data cannot influence the benchmarks
    overall = train_base[GROUP_STATS].median()

    for group in ("project_category", "primary_language"):
        group_medians = train_base.groupby(group)[GROUP_STATS].median()
        for column in GROUP_STATS:
            name = f"{column}_rel_{group}"
            medians = group_medians[column]

            # fall back to the overall training median for unseen or unmeasured groups
            train_typical = train_base[group].map(medians).fillna(overall[column])
            test_typical = test_base[group].map(medians).fillna(overall[column])
            train_features[name] = train_base[column] - train_typical
            test_features[name] = test_base[column] - test_typical

    return train_features, test_features


def add_activity_features(base):
    # estimate how many source lines are present from the file count and average file length
    source = (base["num_source_files"] * base["avg_file_length"]).round().fillna(0)
    added = base["lines_added_total"]
    churn = added + base["lines_deleted_total"]
    commits = base["num_commits"]

    # a rate with zero days or authors is undefined, so represent it as missing
    days = base["active_commit_days"].replace(0, np.nan)
    authors = base["num_commit_authors"].replace(0, np.nan)
    typical_churn = base["median_lines_per_commit"] * commits

    # estimate where the work happened using initial uploads, later changes, and commit patterns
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


def predict_xgboost(train_features, log_target, test_features, *, depth, seeds):
    train_encoded = train_features.copy()
    test_encoded = test_features.copy()

    # give XGBoost the same category definitions for training and prediction
    for column in CATEGORIES:
        train_encoded[column] = train_encoded[column].astype("category")
        test_encoded[column] = test_encoded[column].astype(train_encoded[column].dtype)

    predictions = []
    for seed in seeds:
        # shallow trees and row and column sampling help limit overfitting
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
        model.fit(train_encoded, log_target)
        predictions.append(model.predict(test_encoded))

    return np.mean(predictions, axis=0)


def predict_catboost(train_features, log_target, test_features):
    # CatBoost learns from the original category labels listed in cat_features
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
        model.fit(train_features, log_target)
        predictions.append(model.predict(test_features))

    return np.mean(predictions, axis=0)


def predict_hours(train, test):
    """Fit the XGBoost and CatBoost blend on the supplied training rows."""
    # RMSLE measures errors in log space, so train the models on log(1 + hours)
    log_target = np.log1p(train["hours_spent"].to_numpy(dtype=float))
    train_base = prepare_base_features(train)
    test_base = prepare_base_features(test)
    train_rich, test_rich = add_relative_features(train_base, test_base)

    # the main models use language and category comparisons, The third model uses activity rates
    xgb = predict_xgboost(train_rich, log_target, test_rich, depth=4, seeds=MODEL_SEEDS)
    cat = predict_catboost(train_rich, log_target, test_rich)
    activity = predict_xgboost(
        add_activity_features(train_base),
        log_target,
        add_activity_features(test_base),
        depth=3,
        seeds=(42,),
    )

    # normalize the main blend, give the activity model 15%, then convert back to hours
    tree_blend = (0.2592 * xgb + 0.164 * cat) / (0.2592 + 0.164)
    blended_log_prediction = 0.85 * tree_blend + 0.15 * activity
    return np.expm1(blended_log_prediction).clip(0.1, 140.7)


def main():
    # haggle places both CSVs beside this script, the practice folder supports local notebook runs
    data_dir = Path(__file__).resolve().parent
    practice_dir = data_dir / "local_test"
    if (
        not (data_dir / "test.csv").exists()
        and (practice_dir / "train.csv").is_file()
        and (practice_dir / "test.csv").is_file()
    ):
        data_dir = practice_dir
        print("Using the notebook's practice data in local_test.")

    # read each project ID as text to preserve its original form
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv", dtype={"project_id": str})
    hours = predict_hours(train, test)

    # validate the length and values before writing the CSV
    if hours.shape != (len(test),):
        raise ValueError(f"Expected one prediction for each of the {len(test)} test projects.")
    if not np.isfinite(hours).all() or (hours < 0).any():
        raise ValueError("Predicted hours must be finite and nonnegative.")

    # pair predictions with IDs in the same order as test.csv
    predictions = pd.DataFrame({"project_id": test["project_id"], "hours_spent": hours})
    output_path = data_dir / "predictions.csv"
    predictions.to_csv(output_path, index=False)
    print(f"Wrote {len(predictions)} predictions to {output_path}")


# run the submission only when this file is executed directly
if __name__ == "__main__":
    main()
