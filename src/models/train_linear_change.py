import numpy as np
import pandas as pd

from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import APP_OUT, DATA_PROCESSED
from src.models.features import prepare_features
from src.models.train_utils import (
    TARGET_COLS,
    generate_insight_row,
    save_training_artifacts,
    spatial_split,
    spatial_stress_split,
    summarize_stress_metrics,
    summarize_target_metrics,
)
from src.utils_dirs import ensure_dirs


# Internal short name used when saving outputs/files.
MODEL_NAME = "linear"

# Human-readable model name for reports or UI labels.
MODEL_LABEL = "Ridge Regression"


def build_model():
    """
    Create and return the training pipeline.

    Pipeline steps:
    1. StandardScaler:
       Standardizes each feature so that it has mean 0 and variance 1.
       This is important for Ridge regression because regularization is
       sensitive to feature scale.

    2. RidgeCV:
       Ridge regression with built-in cross-validation over a range of
       alpha values. The best alpha is selected automatically.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", RidgeCV(alphas=np.logspace(-3, 3, 20))),
    ])


def build_importance_df(model, feature_cols, target_col):
    """
    Build a feature importance table from the trained Ridge model.

    For linear models like Ridge, the coefficients can be used as a measure
    of feature importance:
    - Positive coefficient -> feature increases prediction
    - Negative coefficient -> feature decreases prediction
    - Larger absolute value -> stronger influence

    Parameters
    ----------
    model : sklearn Pipeline
        Trained pipeline containing the Ridge model.
    feature_cols : list[str]
        Names of input feature columns.
    target_col : str
        Name of the target column currently being modeled.

    Returns
    -------
    pd.DataFrame
        DataFrame containing feature names, raw coefficients, absolute
        importance, target name, and model name.
    """
    # Extract the fitted Ridge model from the pipeline.
    ridge = model.named_steps["ridge"]

    # Create a table of coefficients for each feature.
    coef_df = pd.DataFrame({
        "feature": feature_cols,
        "importance": ridge.coef_,
        "target": target_col,
        "model": MODEL_NAME,
    })

    # Absolute coefficient magnitude is often useful for ranking importance.
    coef_df["abs_importance"] = coef_df["importance"].abs()
    return coef_df


def train_for_target(df, feature_cols, target_col):
    """
    Train and evaluate the model for one target column using the standard
    spatial train/test split.


    Parameters
    ----------
    df : pd.DataFrame
        Full modeling dataset.
    feature_cols : list[str]
        Names of feature columns used as model inputs.
    target_col : str
        Name of the target column to predict.

    Returns
    -------
    tuple
        (
            metrics: dict,
            coef_df: pd.DataFrame
        )
    """
    # Perform the standard spatial split.
    # threshold is returned by the utility, though not used later here.
    train, test, threshold = spatial_split(df)

    # Extract training features and labels.
    X_train = train[feature_cols].values
    y_train = train[target_col].values

    # Extract test features and labels.
    X_test = test[feature_cols].values
    y_test = test[target_col].values

    # Build and train the model.
    model = build_model()
    model.fit(X_train, y_train)

    # Generate predictions for both training and test sets.
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # Summarize performance metrics for this target.
    metrics = summarize_target_metrics(
        model_name=MODEL_NAME,
        target_col=target_col,
        y_train=y_train,
        y_train_pred=y_train_pred,
        y_test=y_test,
        y_test_pred=y_test_pred,
    )

    # Build feature importance DataFrame from model coefficients.
    coef_df = build_importance_df(model, feature_cols, target_col)

    return metrics, coef_df


def stress_test_for_target(df, feature_cols, target_col):
    """
    Run a stress-test evaluation for one target column using a harder spatial
    split that separates a challenging region of the data.

    Parameters
    ----------
    df : pd.DataFrame
        Full modeling dataset.
    feature_cols : list[str]
        Names of feature columns used as model inputs.
    target_col : str
        Name of the target column to predict.

    Returns
    -------
    dict
        Stress-test metrics for the given target.
    """
    # Perform the stress split.
    # middle, q_train, and q_stress are returned by the utility for possible
    # diagnostics, although they are not directly used in this function.
    train, middle, stress, q_train, q_stress = spatial_stress_split(df)

    # Extract training features and labels.
    X_train = train[feature_cols].values
    y_train = train[target_col].values

    # Extract stress-test features and labels.
    X_stress = stress[feature_cols].values
    y_stress = stress[target_col].values

    # Train the model on the training partition.
    model = build_model()
    model.fit(X_train, y_train)

    # Predict only on the stress partition.
    y_stress_pred = model.predict(X_stress)

    # Summarize performance under stress conditions.
    metrics = summarize_stress_metrics(
        model_name=MODEL_NAME,
        target_col=target_col,
        y_stress=y_stress,
        y_stress_pred=y_stress_pred,
    )

    return metrics


def main():
    """
    Main training entry point.

    """
    # Ensure project directories exist before writing outputs.
    ensure_dirs()

    # Make sure the application output directory is available.
    APP_OUT.mkdir(parents=True, exist_ok=True)

    # Load the processed dataset used for modeling.
    df = pd.read_csv(DATA_PROCESSED / "modeling_dataset_2020_2021.csv")

    # Prepare engineered features and get the final feature column list.
    df, feature_cols = prepare_features(df)

    # Remove rows with missing values in any required feature or target.
    df = df.dropna(subset=feature_cols + TARGET_COLS)

    # Containers for results across all targets.
    all_metrics = []
    all_importances = []
    all_insights = []

    # Train and evaluate a separate model for each target column.
    for target_col in TARGET_COLS:
        # Standard train/test evaluation.
        test_metrics, coef_df = train_for_target(df, feature_cols, target_col)

        # Stress-test evaluation.
        stress_metrics = stress_test_for_target(df, feature_cols, target_col)

        # Merge both metric dictionaries into one record.
        merged_metrics = {}
        merged_metrics.update(test_metrics)
        merged_metrics.update(stress_metrics)

        # Generate one summarized insight row for reporting.
        insight_row = generate_insight_row(
            model_name=MODEL_NAME,
            target_col=target_col,
            test_metrics=test_metrics,
            stress_metrics=stress_metrics,
        )

        # Store outputs for later saving.
        all_metrics.append(merged_metrics)
        all_importances.append(coef_df)
        all_insights.append(insight_row)

    # Save all generated artifacts to disk.
    save_training_artifacts(
        app_out=APP_OUT,
        model_name=MODEL_NAME,
        metrics_rows=all_metrics,
        importance_frames=all_importances,
        insight_rows=all_insights,
    )


# Run the training script only when this file is executed directly.
if __name__ == "__main__":
    main()