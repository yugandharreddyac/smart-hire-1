import pandas as pd

# Load dataset
df = pd.read_csv("dataset/Resume.csv")

print("Dataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

print("\nCategories:")
print(df["Category"].value_counts())