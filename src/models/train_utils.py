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

def spatial_stress_split(df, train_frac=0.6, stress_frac=0.2):
    """
    Harder spatial stress test:
    - leftmost 60% = train
    - rightmost 20% = stress test
    - middle 20% = unused gap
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

    return np.mean(true_sign == pred_sign)