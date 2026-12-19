"""Feature preparation shared by training and the app (must be importable for joblib)."""
import numpy as np

BINARY = ["schoolsup", "famsup", "paid", "activities",
          "nursery", "higher", "internet", "romantic"]


def prepare_features(X):
    """Same steps as Week 3: engineered features + yes/no -> 1/0."""
    X = X.copy()
    X["parental_education_mean"] = X[["Medu", "Fedu"]].mean(axis=1, skipna=False)
    X["log_absences"] = np.log1p(X["absences"])
    for col in BINARY:
        X[col] = X[col].map({"yes": 1, "no": 0})
    return X
