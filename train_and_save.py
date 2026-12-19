"""Rebuild the Week 3 best model (SVR pipeline) and save it to model.joblib."""
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import SVR

from features import BINARY, prepare_features

df = pd.read_csv("student-por.csv", sep=";")
assert df.shape == (649, 33), "Use the original Portuguese dataset."

data = df.dropna(subset=["G3"])
y = data["G3"]
X = data.drop(columns=["G3", "G1", "G2"])  # raw inputs, as the app will send them

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Column groups exactly as make_preprocessor() in Week 3
prepared = prepare_features(X_train)
nominal = prepared.select_dtypes(exclude="number").columns.tolist()
numeric = [c for c in prepared.select_dtypes(include="number").columns
           if c not in BINARY]

preprocess = ColumnTransformer([
    ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), numeric),
    ("nominal", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("encoder", OneHotEncoder(handle_unknown="ignore",
                                                    sparse_output=False))]), nominal),
    ("binary", Pipeline([("imputer", SimpleImputer(strategy="most_frequent"))]), BINARY)])

model = Pipeline([
    ("features", FunctionTransformer(prepare_features)),
    ("preprocess", preprocess),
    ("model", SVR(kernel="rbf", C=1.0, epsilon=0.1, gamma="scale"))])

cv = KFold(n_splits=5, shuffle=True, random_state=42)
cv_rmse = -cross_val_score(model, X_train, y_train, cv=cv,
                           scoring="neg_root_mean_squared_error")
model.fit(X_train, y_train)
pred = model.predict(X_test)

print(f"scikit-learn {sklearn.__version__}")
print(f"Test RMSE: {np.sqrt(mean_squared_error(y_test, pred)):.3f}  (Week 3: 2.873)")
print(f"Test MAE:  {mean_absolute_error(y_test, pred):.3f}  (Week 3: 2.099)")
print(f"Test R2:   {r2_score(y_test, pred):.3f}  (Week 3: 0.154)")
print(f"CV RMSE:   {cv_rmse.mean():.3f} ± {cv_rmse.std():.3f}  (Week 3: 2.728 ± 0.369)")

joblib.dump(model, "model.joblib")
print("Saved model.joblib")
