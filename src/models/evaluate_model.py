import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Load dataset
df = pd.read_csv(
    "../../data/cleaned/cleaned_advertising.csv"
)

X = df[["TV", "radio", "newspaper"]]
y = df["sales"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Load scaler
scaler = pickle.load(
    open("../../saved_models/scaler.pkl", "rb")
)

# Scale
X_test = scaler.transform(X_test)

# Load model
model = pickle.load(
    open("../../saved_models/linear_regression.pkl", "rb")
)

# Predictions
y_pred = model.predict(X_test)

# Metrics
mae = mean_absolute_error(y_test, y_pred)

rmse = np.sqrt(
    mean_squared_error(y_test, y_pred)
)

r2 = r2_score(y_test, y_pred)

print("MAE :", mae)
print("RMSE:", rmse)
print("R2  :", r2)