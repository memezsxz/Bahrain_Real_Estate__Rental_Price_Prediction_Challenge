from sklearn.model_selection import KFold, cross_validate
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score
)


def evaluate_model(
    model,
    X_train,
    y_train,
    X_test,
    y_test,
    cv=5,
    random_state=42
):
    kf = KFold(
        n_splits=cv,
        shuffle=True,
        random_state=random_state
    )

    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=kf,
        scoring=["r2", "neg_mean_absolute_error"],
        return_train_score=True
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    metrics = {
        "CV Train R2": scores["train_r2"].mean() * 100,
        "CV Train MAE": -scores["train_neg_mean_absolute_error"].mean(),
        "CV R2": scores["test_r2"].mean() * 100,
        "CV MAE": -scores["test_neg_mean_absolute_error"].mean(),
        "Test R2": r2_score(y_test, y_pred) * 100,
        "Test RMSE": root_mean_squared_error(y_test, y_pred),
        "Test MAE": mean_absolute_error(y_test, y_pred)
    }

    return model, metrics