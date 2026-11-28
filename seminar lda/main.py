from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

BASE = Path(__file__).resolve().parent
OUT = BASE / "data_out"
GRAPHICS = BASE / "graphics"
OUT.mkdir(parents=True, exist_ok=True)
GRAPHICS.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")
date = pd.read_csv(BASE / "hernia.csv")

date = date.drop(columns=[c for c in date.columns if c.lower() == "no."], errors="ignore")
clasa = "class"
predictori = [c for c in date.columns if c != clasa]

# Numărul observațiilor pe clasă
clase_count = date[clasa].value_counts().sort_index().rename("Count")
clase_count.index.name = clasa
clase_count.to_csv(OUT / "clase_count.csv")

# Mediile predictorilor pe clasă
medii = date.groupby(clasa)[predictori].mean()
medii.to_csv(OUT / "medii_predictori_pe_clasa.csv")

# Un exemplar de plot: degree_spondylolisthesis pe clasă
plt.figure(figsize=(9, 5))
sns.boxplot(data=date, x=clasa, y="degree_spondylolisthesis", hue=clasa, legend=False)
sns.stripplot(data=date, x=clasa, y="degree_spondylolisthesis", color="black", alpha=0.25)
plt.title("Distribuția degree_spondylolisthesis pe clase")
plt.tight_layout()
plt.savefig(GRAPHICS / "degree_spondylolisthesis_pe_clasa.png", dpi=150)
plt.close()

X = date[predictori]
y = date[clasa]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42
)

lda = LinearDiscriminantAnalysis()
lda.fit(X_train, y_train)
print("classes_:", lda.classes_.tolist())
print("priors_: ", lda.priors_.tolist())

y_pred = lda.predict(X_test)
predictii = pd.DataFrame({"Adevarat": y_test.values, "Predictie": y_pred})
predictii.index = y_test.index
predictii.index.name = "Indice"
predictii.to_csv(OUT / "Predictii_test.csv")

acuratete = accuracy_score(y_test, y_pred)
pd.DataFrame({"Acuratete": [acuratete]}).to_csv(OUT / "Acuratete_lda.csv", index=False)
CM = confusion_matrix(y_test, y_pred, labels=lda.classes_)
pd.DataFrame(CM, index=lda.classes_, columns=lda.classes_).to_csv(OUT / "CM_lda.csv")

# Transformarea setului de antrenare în spațiul discriminant
Z = lda.transform(X_train)
numar_componente = Z.shape[1]
z_cols = [f"Z{i+1}" for i in range(numar_componente)]
z = pd.DataFrame(Z, index=X_train.index, columns=z_cols)
z[clasa] = y_train.values
z.to_csv(OUT / "z.csv", index=True)

if numar_componente >= 2:
    plt.figure(figsize=(9, 7))
    sns.scatterplot(data=z, x="Z1", y="Z2", hue=clasa, palette="tab10", s=55, alpha=0.85)
    pentru_centre = z.groupby(clasa)[["Z1", "Z2"]].mean()
    for nume, rand in pentru_centre.iterrows():
        plt.scatter(rand["Z1"], rand["Z2"], marker="X", s=220, edgecolor="black", label=f"Centru {nume}")
    plt.axhline(0, color="gray", lw=0.8)
    plt.axvline(0, color="gray", lw=0.8)
    plt.title("LDA: scoruri Z1 și Z2 + centrele claselor")
    plt.tight_layout()
    plt.savefig(GRAPHICS / "LDA_Z1_Z2.png", dpi=150)
    plt.close()

# Distribuțiile tuturor predictorilor pe clase
for predictor in predictori:
    plt.figure(figsize=(9, 5))
    sns.kdeplot(data=date, x=predictor, hue=clasa, common_norm=False, fill=True, alpha=0.25)
    plt.title(f"Distribuția {predictor} pe clase")
    plt.tight_layout()
    plt.savefig(GRAPHICS / f"distributie_{predictor}.png", dpi=150)
    plt.close()

# Interpretare simplă: raportul dintre dispersia mediilor și dispersia internă
media_globala = X.mean()
SS_between = sum(len(grup) * ((grup[predictori].mean() - media_globala) ** 2).sum() for _, grup in date.groupby(clasa))
# mărime discriminativă robustă: LDA utilizează coeficienții absoluti normalizați
coef_normat = np.abs(lda.coef_).sum(axis=0)
discriminativ = pd.Series(coef_normat, index=predictori).sort_values(ascending=False)
most = discriminativ.index[0]

interpretare = (
    f"Acuratete pe test: {acuratete:.3f}. "
    f"Dintre predictori, '{most}' pare cel mai discriminativ în modelul LDA, "
    "deoarece are suma absolută cea mai mare a coeficienților LD normalizați și separările vizuale "
    "pe graficele claselor sunt consistente."
)
print(interpretare)
(OUT / "Interpretare.txt").write_text(interpretare, encoding="utf-8")
