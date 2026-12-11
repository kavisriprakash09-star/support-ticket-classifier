import pandas as pd

df = pd.read_csv("data/customer_support_tickets.csv")

print("Shape (rows, columns):", df.shape)
print("\nColumns:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isnull().sum())

print("\nFirst 3 rows:")
print(df.head(3).T)
