from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from notebooks.scripts.encoding import encode_features

# notebooks/data, found from this file so it works from any folder (e.g. drafts/)
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def load_data(
        train_path=DATA_DIR / "train_proccessed.parquet",
        test_path=DATA_DIR / "test_proccessed.parquet"
) -> pd.DataFrame:
    """
    Loads train and test and stacks them into one frame.
    A "_source" column marks where each row came from so they can be split back later.
    """
    df_train = pd.read_parquet(train_path)
    df_test = pd.read_parquet(test_path)

    df_train["_source"] = "train"
    df_test["_source"] = "test"

    return pd.concat([df_train, df_test], ignore_index=True)


def split_back(df, target="rent") -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Splits the combined frame back into train and test.
    The target column is dropped from test since it has no labels.
    """
    df_train = df[df["_source"] == "train"].drop(columns="_source")
    df_test = df[df["_source"] == "test"].drop(columns=["_source", target])

    df_train.rent = df_train.rent.astype(int)

    return df_train.reset_index(drop=True), df_test.reset_index(drop=True)


def fill_median(df, columns) -> pd.DataFrame:
    """
    Fills missing values in each column with that column's median.
    """
    df = df.copy()

    for col in columns:
        df[col] = df[col].fillna(df[col].median())

    return df


def get_xy(df_train, target="rent") -> tuple[pd.DataFrame, pd.Series]:
    """
    Returns the numeric features (X) and the target (y).
    """
    X = df_train.select_dtypes(include="number").drop(columns=[target])
    y = df_train[target]

    return X, y


def split_data(X, y, test_size=0.2, random_state=42) -> list:
    """
    Train / test split with the project's default settings.
    Returns X_train, X_test, y_train, y_test.
    """
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state
    )


def prepare_data(df=None, encode_cols=("city", "area", "agency")) -> tuple:
    """
    Runs the base model setup in one go: load, one-hot encode, fill missing dates,
    split back into train / test, then train / test split.
    Same steps as 04_base_model.
        X_train, X_test, y_train, y_test, X_submit, df_test = prepare_data()
    """
    if df is None:
        df = load_data()
    else:
        df = df.copy()

    df = encode_features(df, columns=list(encode_cols))
    df = fill_median(df, ["recorded_date"])

    df_train, df_test = split_back(df)

    X, y = get_xy(df_train)
    X_train, X_test, y_train, y_test = split_data(X, y)

    X_submit = df_test[X_train.columns]

    return X_train, X_test, y_train, y_test, X_submit, df_test