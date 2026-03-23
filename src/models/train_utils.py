import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, r2_score


TARGET_COLS = ["d_built", "d_veg", "d_water"]


def spatial_split(df, holdout_frac=0.25):
    """
    Split dataset spatially using centroid x coordinate.
    Rightmost fraction is test set.
    """
    threshold = df["cx"].quantile(1 - holdout_frac)
    train = df[df["cx"] < threshold].copy()
    test = df[df["cx"] >= threshold].copy()
    return train, test, threshold


def spatial_stress_split(df, train_frac=0.6, stress_frac=0.2):
    """
    Harder spatial stress test:
    - leftmost train_frac = train
    - rightmost stress_frac = stress test
    - middle gap = unused
    """
    q_train = df["cx"].quantile(train_frac)
    q_stress = df["cx"].quantile(1 - stress_frac)

    train = df[df["cx"] < q_train].copy()
    middle = df[(df["cx"] >= q_train) & (df["cx"] < q_stress)].copy()
    stress = df[df["cx"] >= q_stress].copy()

    return train, middle, stress, q_train, q_stress


def sign_accuracy(y_true, y_pred, tol=0.01):
    """
    Measure whether direction of change is predicted correctly.
    Small changes within tolerance are considered 'no change'.
    """
    def sign(x):
        if abs(x) < tol:
            return 0
        return np.sign(x)

    true_sign = np.vectorize(sign)(y_true)
    pred_sign = np.vectorize(sign)(y_pred)
    return float(np.mean(true_sign == pred_sign))


def false_change_rate(y_true, y_pred, tol=0.01):
    """
    False positive / false negative rate for predicted change events.
    """
    true_change = np.abs(y_true) > tol
    pred_change = np.abs(y_pred) > tol

    n_no_change = np.sum(true_change == 0)
    n_change = np.sum(true_change == 1)

    false_pos = (
        np.sum((pred_change == 1) & (true_change == 0)) / n_no_change
        if n_no_change > 0 else 0.0
    )
    false_neg = (
        np.sum((pred_change == 0) & (true_change == 1)) / n_change
        if n_change > 0 else 0.0
    )

    return float(false_pos), float(false_neg)


def compute_metrics(y_true, y_pred, prefix):
    return {
        f"{prefix}_mae": mean_absolute_error(y_true, y_pred),
        f"{prefix}_r2": r2_score(y_true, y_pred),
        f"{prefix}_sign_accuracy": sign_accuracy(y_true, y_pred),
    }


def summarize_target_metrics(model_name, target_col, y_train, y_train_pred, y_test, y_test_pred):
    metrics = {"model": model_name, "target": target_col}
    metrics.update(compute_metrics(y_train, y_train_pred, "train"))
    metrics.update(compute_metrics(y_test, y_test_pred, "test"))

    fp_rate, fn_rate = false_change_rate(y_test, y_test_pred)
    metrics["test_false_positive_rate"] = fp_rate
    metrics["test_false_negative_rate"] = fn_rate
    return metrics


def summarize_stress_metrics(model_name, target_col, y_stress, y_stress_pred):
    metrics = {"model": model_name, "target": target_col}
    metrics.update(compute_metrics(y_stress, y_stress_pred, "stress"))
    return metrics


def generate_insight_row(model_name, target_col, test_metrics, stress_metrics):
    test_mae = test_metrics.get("test_mae", np.nan)
    test_r2 = test_metrics.get("test_r2", np.nan)
    test_sign = test_metrics.get("test_sign_accuracy", np.nan)

    stress_mae = stress_metrics.get("stress_mae", np.nan)
    stress_sign = stress_metrics.get("stress_sign_accuracy", np.nan)

    fp_rate = test_metrics.get("test_false_positive_rate", np.nan)
    fn_rate = test_metrics.get("test_false_negative_rate", np.nan)

    stress_mae_ratio = stress_mae / test_mae if pd.notna(test_mae) and test_mae > 0 else np.nan
    stress_sign_drop = test_sign - stress_sign if pd.notna(test_sign) and pd.notna(stress_sign) else np.nan

    notes = []

    if pd.isna(test_r2):
        notes.append("Test R2 is unavailable.")
    elif test_r2 < 0:
        notes.append("Test R2 is negative, so the model does not generalize well for this target.")
    elif test_r2 < 0.1:
        notes.append("Test R2 is weak, so predictions capture limited variation.")
    else:
        notes.append("Test R2 is positive, so the model captures some meaningful variation.")

    if pd.isna(test_sign):
        notes.append("Direction-of-change accuracy is unavailable.")
    elif test_sign >= 0.7:
        notes.append("Direction-of-change prediction is fairly reliable.")
    elif test_sign >= 0.55:
        notes.append("Direction-of-change prediction is moderate.")
    else:
        notes.append("Direction-of-change prediction is weak.")

    if pd.notna(stress_mae_ratio) and stress_mae_ratio > 1.2:
        notes.append("Performance worsens noticeably under the harder spatial stress split.")
    else:
        notes.append("Stress-test degradation is limited.")

    if pd.notna(fp_rate) and pd.notna(fn_rate):
        if fp_rate > fn_rate + 0.05:
            notes.append("The model tends to over-predict change where little or no change occurred.")
        elif fn_rate > fp_rate + 0.05:
            notes.append("The model tends to miss real change events.")
        else:
            notes.append("False positives and false negatives are relatively balanced.")

    return {
        "model": model_name,
        "target": target_col,
        "insight_text": " ".join(notes),
        "stress_mae_ratio": stress_mae_ratio,
        "stress_sign_drop": stress_sign_drop,
        "false_positive_rate": fp_rate,
        "false_negative_rate": fn_rate,
    }


def save_training_artifacts(app_out, model_name, metrics_rows, importance_frames, insight_rows):
    metrics_df = pd.DataFrame(metrics_rows)
    insights_df = pd.DataFrame(insight_rows)
    importances_df = pd.concat(importance_frames, ignore_index=True)

    out_metrics = app_out / f"metrics_{model_name}.csv"
    out_importances = app_out / f"feature_importance_{model_name}.csv"
    out_insights = app_out / f"insights_{model_name}.csv"

    metrics_df.to_csv(out_metrics, index=False)
    importances_df.to_csv(out_importances, index=False)
    insights_df.to_csv(out_insights, index=False)

    print("Saved:", out_metrics)
    print("Saved:", out_importances)
    print("Saved:", out_insights)
    