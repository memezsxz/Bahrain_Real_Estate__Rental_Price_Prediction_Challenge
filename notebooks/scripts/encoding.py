import pandas as pd


def encode_features(df, columns, dummy_na=True, dtype="Int8") -> pd.DataFrame:
    """
    One-hot encodes the given categorical columns.
    Run this on the combined train + test frame so both end up with the same columns.
    """
    return pd.get_dummies(
        df,
        columns=columns,
        dtype=dtype,
        dummy_na=dummy_na
    )
