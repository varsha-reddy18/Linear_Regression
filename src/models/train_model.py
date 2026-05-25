import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

# Load dataset
df = pd.read_csv(
    "../../data/cleaned/cleaned_advertising.csv"
)

# Features & Target
X = df[["TV", "radio", "newspaper"]]
y = df["sales"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Model
model = LinearRegression()

# Training
model.fit(X_train, y_train)

print("Model trained successfully.")

# Save model
pickle.dump(
    model,
    open("../../saved_models/linear_regression.pkl", "wb")
)

# Save scaler
pickle.dump(
    scaler,
    open("../../saved_models/scaler.pkl", "wb")
)

print("Model & scaler saved.")