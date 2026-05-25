# src/data_preprocessing/clean_data.py

import pandas as pd

df = pd.read_csv("../../data/raw/Advertising.csv")

# Remove unwanted columns
if "Unnamed: 0" in df.columns:
    df.drop(columns=["Unnamed: 0"], inplace=True)

# Save cleaned data
df.to_csv("../../data/cleaned/cleaned_advertising.csv", index=False)

print("Cleaned dataset saved successfully.")