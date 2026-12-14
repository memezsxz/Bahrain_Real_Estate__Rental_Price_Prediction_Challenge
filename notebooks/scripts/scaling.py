import pandas as pd
from sklearn.base import TransformerMixin
from sklearn.preprocessing import StandardScaler


def get_binary_cols(X) -> list[str]:
    """
    Returns the columns that only hold 0 / 1 (one-hot columns, flags).
    """
    return [
        col for col in X.columns
        if X[col].dropna().isin([0, 1]).all()
    ]


def scale_features(X_train, *others, scaler=None) -> tuple[pd.DataFrame | TransformerMixin, ...]:
    """
    Fits the scaler on X_train only, then transforms X_train and every other
    frame passed in (X_test, the submission set, ...). Binary columns are left as is.

    Returns the scaled frames in the same order, followed by the fitted scaler:
        X_train_s, X_test_s, scaler = scale_features(X_train, X_test)
    """
    scaler = scaler or StandardScaler()

    binary_cols = get_binary_cols(X_train)
    scale_cols = X_train.columns.difference(binary_cols)

    scaler.fit(X_train[scale_cols])

    scaled = []
    for X in (X_train, *others):
        X_scaled = X[X_train.columns].copy()
        X_scaled[scale_cols] = scaler.transform(X[scale_cols])
        scaled.append(X_scaled)

    return *scaled, scaler
