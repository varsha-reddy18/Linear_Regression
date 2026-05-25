import pickle
import numpy as np
from pathlib import Path

# Get project root directory
BASE_DIR = Path(__file__).resolve().parent.parent.parent

# Model paths
model_path = BASE_DIR / "saved_models" / "linear_regression.pkl"
scaler_path = BASE_DIR / "saved_models" / "scaler.pkl"

# Load model
model = pickle.load(
    open(model_path, "rb")
)

# Load scaler
scaler = pickle.load(
    open(scaler_path, "rb")
)

def predict_sales(tv, radio, newspaper):

    data = np.array([
        [tv, radio, newspaper]
    ])

    scaled_data = scaler.transform(data)

    prediction = model.predict(scaled_data)

    return prediction[0]