import pandas as pd

from notebooks.scripts.data import DATA_DIR


def export_submission(model, X_submission, ids, filename, y_pred=None):
    if y_pred is None:
        y_pred = model.predict(X_submission)

    submission = pd.DataFrame({
        "Property_id": ids,
        "rent": y_pred
    })

    submission.to_csv(DATA_DIR / f"{filename}.csv", index=False)

    return submission
