import pandas as pd
from sklearn.model_selection import train_test_split


def load_data(
    train_path="./data/train_proccessed.parquet",
    test_path="./data/test_proccessed.parquet"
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
