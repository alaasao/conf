import pandas as pd

data = pd.read_csv(
    "./usagers-2024.csv",
    sep=";",
)
data = data.map(lambda value: value.strip() if isinstance(value, str) else value)
data = data.replace(["", ".", "-1", "-1.0", -1], pd.NA)

print(data.describe(include="all"))
print("\nValeurs manquantes par colonne :")
print(data.isna().sum())
