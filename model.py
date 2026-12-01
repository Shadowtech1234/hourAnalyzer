import numpy as np
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits


def fit_predict_blend(X_train, train_log_hours, X_test, numeric_columns, category_columns):
    """Fit both models on the training rows and return blended predictions in hours."""
    numeric_columns = list(numeric_columns)
    category_columns = list(category_columns)
    preprocessing = ColumnTransformer([
        (
            "numeric",
            make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
            numeric_columns,
        ),
        (
            "category",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            category_columns,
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
        cat_features=category_columns,
        random_seed=42,
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
    )

    # Large OpenMP pools can slow down small folds when every thread has little work.
    with threadpool_limits(limits=4, user_api="openmp"):
        hist_model.fit(X_train, train_log_hours)
        hist_log_hours = hist_model.predict(X_test)

    cat_model.fit(X_train, train_log_hours)
    cat_log_hours = cat_model.predict(X_test, thread_count=4)
    return np.expm1((hist_log_hours + cat_log_hours) / 2).clip(min=0)
