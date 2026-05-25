import pandas as pd

df = pd.read_csv("../../data/cleaned/cleaned_advertising.csv")

# Features
X = df[["TV", "radio", "newspaper"]]

# Target
y = df["sales"]

print("Features:")
print(X.head())

print("Target:")
print(y.head())