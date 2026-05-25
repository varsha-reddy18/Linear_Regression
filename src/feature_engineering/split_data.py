import pandas as pd

from sklearn.model_selection import train_test_split

df = pd.read_csv("../../data/cleaned/cleaned_advertising.csv")

X = df[["TV", "radio", "newspaper"]]
y = df["sales"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)