import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.preprocessing import PowerTransformer


def skew_calc(df) -> pd.DataFrame:
    """
    Diagnoses skewness for every numeric column in a DataFrame and recommends a transformation based on the column's skewness and
    minimum value. Binary, encoded, and ID columns are excluded, since skewness isn't a meaningful for them.
    It returns a DataFrame with the following columns:
    Feature, Skewness, Degree, Direction, Recommended Transformation
    """
    # Your code here

    cols = df.select_dtypes(include="number")

    new_df = pd.DataFrame(
        columns=[
            "feature",
            "skewness",
            "degree",
            "direction",
            "recommended_transformation",
        ]
    )
    for col_name, values in cols.items():
        # print(col_name)
        if values.nunique() <= 2:
            continue  # skip binary

        skewness = values.skew()

        # print(values.describe())

        match skewness:
            case s if s < -1:
                degree = "Highly Skewed"
                direction = "Negative"

            case s if s < -0.5:
                degree = "Moderately Skewed"
                direction = "Negative"

            case s if -0.5 <= s <= 0.5:
                degree = "Approximately Symmetric"
                direction = "Symmetric"

            case s if s <= 1:
                degree = "Moderately Skewed"
                direction = "Positive"

            case s if s > 1:
                degree = "Highly Skewed"
                direction = "Positive"

            case _:
                degree = "Undefined"
                direction = "Undefined"

        # print(degree, direction)

        min_value = values.min()

        match degree, direction:  # allows Yeo-Johnson only when min is 0 or negative
            case "Approximately Symmetric", _:
                recommended_transformation = "None"

            case "Highly Skewed", "Positive" if min_value == 0:
                recommended_transformation = "Log Plus One"

            case _, ("Positive" | "Negative") if min_value > 0:
                recommended_transformation = "Box-Cox"

            case _, ("Positive" | "Negative") if min_value <= 0:
                recommended_transformation = "Yeo-Johnson"

            case _:
                recommended_transformation = "None"

        # print(recommended_transformation)

        new_df = pd.concat(
            [
                new_df,
                pd.DataFrame([{
                    "feature": col_name,
                    "skewness": skewness,
                    "degree": degree,
                    "direction": direction,
                    "recommended_transformation": recommended_transformation
                }])
            ],
            axis=0,
            ignore_index=True
        )

    return new_df


def get_adjusted(series: pd.Series, transform: str) -> pd.Series:
    match transform:
        case "Box-Cox":
            pt = PowerTransformer(method="box-cox")
            adjusted = pt.fit_transform(series.to_frame())
        case "Yeo-Johnson":
            pt = PowerTransformer(method="yeo-johnson")
            adjusted = pt.fit_transform(series.to_frame())
        case "Log Plus One":
            adjusted = np.log1p(series)
        case "None":
            adjusted = series

    return pd.Series(
        np.asarray(adjusted).flatten(),  # assisted by chat gpt
        index=series.index,
        name=series.name
    )


def plot_transformations(df, skew_table) -> go.Figure:
    """
    Applies the recommended transformation to each column, then plots the before and after
    distributions side by side with the skewness degree on each subplot.
    """
    # Your code here

    fig = make_subplots(
        rows=skew_table.shape[0],  # fix and make for only ones that need a transform
        cols=2,
        # vertical_spacing=0.05,
        subplot_titles=[" "] * (len(skew_table) * 2)  # assisted by chat gpt
    )

    for i, v in skew_table.iterrows():
        fig.add_histogram(
            x=df[v.feature],
            row=i + 1,  # assisted by chat gpt
            col=1,
            marker_color="#d95f02"
        )

        fig.layout.annotations[i * 2].text = (  # assisted by chat gpt
            f"{v.feature} Before Distribution<br>Skew: {v.skewness:.3f}"
        )

        adjusted = get_adjusted(df[v.feature], v.recommended_transformation)

        fig.add_histogram(
            x=adjusted,
            row=i + 1,  # assisted by chat gpt
            col=2,
            marker_color="#1b9e77"
        )

        fig.layout.annotations[i * 2 + 1].text = (  # assisted by chat gpt
            f"{v.feature} After {v.recommended_transformation}"
            f"<br>Skew: {adjusted.skew():.3f}"
        )

    fig.update_traces(nbinsx=30)
    fig.update_layout(
        height=len(skew_table) * 350,
        showlegend=False
    )

    # fig.show()

    return fig