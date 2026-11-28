from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

BASE = Path(__file__).resolve().parent
OUT = BASE / "data_out"
GRAPHICS = BASE / "graphics"
OUT.mkdir(parents=True, exist_ok=True)
GRAPHICS.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

date = pd.read_csv(BASE / "Wholesale customers data.csv")
variabile = ["Fresh", "Milk", "Grocery", "Frozen", "Detergents_Paper", "Delicassen"]
X = date[variabile].copy()

# Înlocuire generală a valorilor lipsă
for coloana in X.columns:
    if X[coloana].isna().any():
        X[coloana].fillna(X[coloana].mean(), inplace=True)

# Standardizare
scaler = StandardScaler()
X_std = pd.DataFrame(scaler.fit_transform(X), columns=variabile)
X_std.to_csv(OUT / "X_standardizat.csv", index=False)

# Matricea corelațiilor
R = X_std.corr()
R.to_csv(OUT / "R_corelatii.csv")
plt.figure(figsize=(9, 7))
sns.heatmap(R, annot=True, cmap="RdYlBu", center=0, vmin=-1, vmax=1)
plt.title("Matricea corelațiilor")
plt.tight_layout()
plt.savefig(GRAPHICS / "corelograma_corelatii.png", dpi=150)
plt.close()

# PCA
pca = PCA()
scoruri = pca.fit_transform(X_std)
procente = pca.explained_variance_ratio_
cumulate = np.cumsum(procente)
nr_componente = int(np.searchsorted(cumulate, 0.80) + 1)

varianta = pd.DataFrame({
    "Varianta": pca.explained_variance_,
    "Varianta_explicata": procente,
    "Varianta_cumulata": cumulate
}, index=[f"PC{i+1}" for i in range(len(procente))])
varianta.index.name = "Componenta"
varianta.to_csv(OUT / "Varianta_PCA.csv")

print("Procentul explicat pe componente:")
print(pd.Series(procente, index=[f"PC{i+1}" for i in range(len(procente))]))
print("Număr componente pentru cel puțin 80%:", nr_componente)

plt.figure(figsize=(8, 5))
plt.plot(np.arange(1, len(procente) + 1), cumulate, marker="o")
plt.axhline(0.80, color="red", linestyle="--", label="80%")
plt.xticks(np.arange(1, len(procente) + 1))
plt.xlabel("Număr componente")
plt.ylabel("Varianță explicată cumulată")
plt.legend()
plt.tight_layout()
plt.savefig(GRAPHICS / "varianta_cumulata_PCA.png", dpi=150)
plt.close()

# Salvare scoruri și încărcări
scoruri_df = pd.DataFrame(scoruri[:, :nr_componente], columns=[f"PC{i+1}" for i in range(nr_componente)])
scoruri_df.to_csv(OUT / "Scoruri_PCA.csv", index=False)

incarcari = pd.DataFrame(pca.components_.T, index=variabile, columns=[f"PC{i+1}" for i in range(len(procente))])
incarcari.to_csv(OUT / "Incarcarile_PCA.csv")

if nr_componente >= 2:
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=scoruri_df["PC1"], y=scoruri_df["PC2"])
    plt.axhline(0, color="gray", lw=0.8)
    plt.axvline(0, color="gray", lw=0.8)
    plt.title("Primele două componente principale")
    plt.tight_layout()
    plt.savefig(GRAPHICS / "scoruri_PC1_PC2.png", dpi=150)
    plt.close()
