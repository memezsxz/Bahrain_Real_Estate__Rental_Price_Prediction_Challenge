import numpy as np
import pandas as pd


def export_submission(model, X_submission, ids, filename, y_pred=None):

    if y_pred is None:
        y_pred = model.predict(X_submission)

    submission = pd.DataFrame({
        "Property_id": ids,
        "rent": y_pred
    })

    submission.to_csv(f"./data/{filename}.csv", index=False)

    return submission