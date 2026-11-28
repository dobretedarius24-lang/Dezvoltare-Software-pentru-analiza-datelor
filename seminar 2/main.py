from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from functii_online import nan_replace_df, salvare_matrice

BASE = Path(__file__).resolve().parent
OUT = BASE / "data_out"
OUT.mkdir(parents=True, exist_ok=True)

# Cerințele 1-2: încărcare și valori lipsă
df = pd.read_csv(BASE / "winequality-red.csv", sep=";")
print("Shape:", df.shape)
print("Primele 5 rânduri:")
print(df.head())
print("Tipurile coloanelor:")
print(df.dtypes)

nan_replace_df(df)
assert not df.isna().any().any(), "Au rămas valori lipsă!"

# Cerința 3
df[df["quality"] >= 7].to_csv(OUT / "vinuri_calitate_min7.csv", index=False)

# Cerința 4
df.nlargest(50, "alcohol").to_csv(OUT / "top50_alcool.csv", index=False)

# Cerința 5
medii_pe_calitate = df.groupby("quality", as_index=True)[["alcohol", "pH"]].mean()
medii_pe_calitate.index.name = "quality"
medii_pe_calitate.to_csv(OUT / "medii_pe_calitate.csv")

# Cerința 6
df["aciditate_totala"] = df["fixed acidity"] + df["volatile acidity"] + df["citric acid"]
df[["quality", "alcohol", "aciditate_totala", "pH"]].to_csv(OUT / "vinuri_cu_aciditate.csv", index=False)

# Cerința 7
calitate_max_alcool = medii_pe_calitate["alcohol"].idxmax()
pd.DataFrame({"quality": [calitate_max_alcool]}).to_csv(OUT / "calitate_max_alcool.csv", index=False)

# Cerința 8
coloane_corelatii = ["fixed acidity", "volatile acidity", "citric acid", "alcohol", "quality"]
R = df[coloane_corelatii].corr()
R.to_csv(OUT / "R.csv")

# Cerința 9 - deviație standard populație (ddof=0)
df["alcohol_std"] = (df["alcohol"] - df["alcohol"].mean()) / df["alcohol"].std(ddof=0)
df[["alcohol", "alcohol_std"]].to_csv(OUT / "alcohol_standardizat.csv", index=False)

# Cerința 10
primele20 = df.head(20)
coloane = ["fixed acidity", "volatile acidity", "alcohol"]
X_standardizat = (primele20[coloane] - primele20[coloane].mean()) / primele20[coloane].std(ddof=0)
d = cdist(X_standardizat.values, X_standardizat.values, metric="euclidean")
salvare_matrice(d, [f"v{i+1}" for i in range(20)], [f"v{i+1}" for i in range(20)], OUT / "d_euclid_20.csv")

print("Calitate cu alcool maxim:", calitate_max_alcool)
print("Toate fișierele au fost salvate în:", OUT)
