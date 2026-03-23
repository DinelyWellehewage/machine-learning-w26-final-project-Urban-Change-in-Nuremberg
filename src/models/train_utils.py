import numpy as np


def spatial_split(df, holdout_frac=0.25):
    """
    Split dataset spatially using centroid x coordinate.
    Rightmost fraction is test set.
    """
    threshold = df["cx"].quantile(1 - holdout_frac)
    train = df[df["cx"] < threshold].copy()
    test = df[df["cx"] >= threshold].copy()
    return train, test, threshold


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

    return np.mean(true_sign == pred_sign)