import pandas as pd

from sklearn.ensemble import RandomForestRegressor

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


# Short internal name used for saved files, metrics, and outputs.
MODEL_NAME = "rf"

# Human-readable model name for reports and summaries.
MODEL_LABEL = "Random Forest"


def build_model():
    """
    Create and return the Random Forest regression model.

    Random Forest is an ensemble learning method that builds many decision
    trees and combines their predictions. This helps improve performance
    and reduce overfitting compared to using a single decision tree.

    Model settings:
    - n_estimators=300:
      Build 300 trees in the forest.
    - max_depth=None:
      Allow trees to grow until other stopping conditions are met.
    - min_samples_split=5:
      A node must have at least 5 samples before it can be split.
    - min_samples_leaf=2:
      Each leaf node must contain at least 2 samples.
    - random_state=42:
      Makes results reproducible.
    - n_jobs=-1:
      Use all available CPU cores for faster training.
    """
    return RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )


def build_importance_df(model, feature_cols, target_col):
    """
    Build a feature importance DataFrame from the trained Random Forest model.

    Random Forest provides feature importance scores through the
    `feature_importances_` attribute. These values indicate how useful each
    feature was in reducing prediction error across the trees.

    Parameters
    ----------
    model : RandomForestRegressor
        A trained Random Forest model.
    feature_cols : list[str]
        Names of the input feature columns.
    target_col : str
        Name of the target column currently being predicted.

    Returns
    -------
    pd.DataFrame
        A DataFrame containing:
        - feature name
        - importance score
        - target column name
        - model name

        The rows are sorted from most important feature to least important.
    """
    imp_df = pd.DataFrame({
        "feature": feature_cols,
        "importance": model.feature_importances_,
        "target": target_col,
        "model": MODEL_NAME,
    }).sort_values("importance", ascending=False)

    return imp_df


def train_for_target(df, feature_cols, target_col):
    """
    Train and evaluate the Random Forest model for a single target column.

    Parameters
    ----------
    df : pd.DataFrame
        Full modeling dataset.
    feature_cols : list[str]
        Columns used as model input features.
    target_col : str
        The target variable to predict.

    Returns
    -------
    tuple
        (
            metrics: dict,
            imp_df: pd.DataFrame
        )
    """
    # Split the data into training and test sets using the spatial split rule.
    # threshold is returned for reference/debugging, although it is not used here.
    train, test, threshold = spatial_split(df)

    # Extract training features and target values.
    X_train = train[feature_cols].values
    y_train = train[target_col].values

    # Extract test features and target values.
    X_test = test[feature_cols].values
    y_test = test[target_col].values

    # Build and train the model.
    model = build_model()
    model.fit(X_train, y_train)

    # Generate predictions for both training and test data.
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # Compute evaluation metrics for this target.
    metrics = summarize_target_metrics(
        model_name=MODEL_NAME,
        target_col=target_col,
        y_train=y_train,
        y_train_pred=y_train_pred,
        y_test=y_test,
        y_test_pred=y_test_pred,
    )

    # Build a feature-importance table for this trained model.
    imp_df = build_importance_df(model, feature_cols, target_col)

    return metrics, imp_df


def stress_test_for_target(df, feature_cols, target_col):
    """
    Perform a stress-test evaluation for a single target column.

    This uses a more difficult spatial split where the model is trained on
    one region and tested on a separate "stress" region. This helps measure
    how well the model generalizes under harder spatial conditions.

    Parameters
    ----------
    df : pd.DataFrame
        Full modeling dataset.
    feature_cols : list[str]
        Columns used as model input features.
    target_col : str
        The target variable to predict.

    Returns
    -------
    dict
        Stress-test metrics for the selected target column.
    """
    # Split the data into train / middle / stress groups.
    # middle, q_train, and q_stress are returned by the utility function
    # for additional analysis, though they are not directly used here.
    train, middle, stress, q_train, q_stress = spatial_stress_split(df)

    # Extract training features and target values.
    X_train = train[feature_cols].values
    y_train = train[target_col].values

    # Extract stress-test features and target values.
    X_stress = stress[feature_cols].values
    y_stress = stress[target_col].values

    # Build and train the model on the training subset only.
    model = build_model()
    model.fit(X_train, y_train)

    # Predict on the stress subset.
    y_stress_pred = model.predict(X_stress)

    # Compute stress-test evaluation metrics.
    metrics = summarize_stress_metrics(
        model_name=MODEL_NAME,
        target_col=target_col,
        y_stress=y_stress,
        y_stress_pred=y_stress_pred,
    )

    return metrics


def main():
    """
    Main training workflow.

    """
    # Ensure required project directories exist.
    ensure_dirs()

    # Ensure the application output directory exists.
    APP_OUT.mkdir(parents=True, exist_ok=True)

    # Load the processed modeling dataset from disk.
    df = pd.read_csv(DATA_PROCESSED / "modeling_dataset_2020_2021.csv")

    # Prepare features and get the list of usable feature columns.
    df, feature_cols = prepare_features(df)

    # Drop rows that have missing values in any required feature or target.
    df = df.dropna(subset=feature_cols + TARGET_COLS)

    # Lists used to collect results across all targets.
    all_metrics = []
    all_importances = []
    all_insights = []

    # Train and evaluate a separate model for each target column.
    for target_col in TARGET_COLS:
        # Standard spatial train/test evaluation.
        test_metrics, imp_df = train_for_target(df, feature_cols, target_col)

        # Harder stress-test evaluation.
        stress_metrics = stress_test_for_target(df, feature_cols, target_col)

        # Combine standard and stress-test metrics into one dictionary.
        merged_metrics = {}
        merged_metrics.update(test_metrics)
        merged_metrics.update(stress_metrics)

        # Generate a summarized insight row for reporting.
        insight_row = generate_insight_row(
            model_name=MODEL_NAME,
            target_col=target_col,
            test_metrics=test_metrics,
            stress_metrics=stress_metrics,
        )

        # Store outputs for final saving.
        all_metrics.append(merged_metrics)
        all_importances.append(imp_df)
        all_insights.append(insight_row)

    # Save all training outputs such as metrics and feature importances.
    save_training_artifacts(
        app_out=APP_OUT,
        model_name=MODEL_NAME,
        metrics_rows=all_metrics,
        importance_frames=all_importances,
        insight_rows=all_insights,
    )


# Run the script only when executed directly, not when imported as a module.
if __name__ == "__main__":
    main()