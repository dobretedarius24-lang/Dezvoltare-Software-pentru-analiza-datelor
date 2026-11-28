from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
OUT = BASE / "data_out"
OUT.mkdir(parents=True, exist_ok=True)

industria = pd.read_csv(BASE / "IndustriaAlimentara.csv", index_col="Siruta")
populatie = pd.read_csv(BASE / "PopulatieLocalitati.csv", index_col="Siruta")
coduri_judete = pd.read_csv(BASE / "Coduri_Judete.csv")

activitati = ["Carne", "Peste", "LegumeFructe", "Uleiuri", "Lactate", "Morarit", "Panificatie"]

# Cerința 1
cerinta1 = industria[industria[activitati].sum(axis=1) > 0]
cerinta1.to_csv(OUT / "Cerinta1.csv")

# Cerința 2: procentul fiecărei activități în totalul localității
cerinta2 = industria[activitati].div(industria[activitati].sum(axis=1).replace(0, np.nan), axis=0) * 100
cerinta2.insert(0, "Localitate", industria["Localitate"])
cerinta2.round(3).to_csv(OUT / "Cerinta2.csv")

# Unificare localitate-populație-județ
merged = industria[activitati + ["Localitate"]].join(populatie[["Judet", "Populatie"]], how="inner")

# Cerința 3: ponderea angajaților industriei în populație, la nivel de județ
judet_angajati = merged.groupby("Judet")[activitati].sum()
judet_populatie = merged.groupby("Judet")["Populatie"].sum()
pondere = judet_angajati.sum(axis=1) / judet_populatie
cerinta3 = pondere.rename("Pondere").sort_values(ascending=False)
cerinta3.to_csv(OUT / "Cerinta3.csv")

# Cerința 4: activitatea dominantă la nivel de județ
cerinta4 = judet_angajati.idxmax(axis=1).rename("Activitate")
cerinta4.to_csv(OUT / "Cerinta4.csv")

# Cerința 5: media ponderată pe activitate la nivel de regiune
cu_regiune = merged.merge(
    coduri_judete[["IndicativJudet", "Regiune"]],
    left_on="Judet",
    right_on="IndicativJudet",
    how="left"
)

def medie_ponderata(grup):
    populatie_totala = grup["Populatie"].sum()
    if populatie_totala == 0:
        return pd.Series({coloana: 0.0 for coloana in activitati})
    return pd.Series({coloana: (grup[coloana] * grup["Populatie"]).sum() / populatie_totala for coloana in activitati})

cerinta5 = cu_regiune.groupby("Regiune").apply(medie_ponderata, include_groups=False)
cerinta5.round(3).to_csv(OUT / "Cerinta5.csv")

# Cerința 6: indici de localizare la nivel de județ
total_national = judet_angajati.sum(axis=0)
populatie_nationala = judet_populatie.sum()
cerinta6 = judet_angajati.div(total_national, axis=1).div(judet_populatie.div(populatie_nationala), axis=0)
cerinta6.round(3).to_csv(OUT / "Cerinta6.csv")

print("Cerinta 1:", cerinta1.shape)
print("Cerinta 2:", cerinta2.shape)
print("Cerinta 3:", cerinta3.shape)
print("Cerinta 4:", cerinta4.shape)
print("Cerinta 5:", cerinta5.shape)
print("Cerinta 6:", cerinta6.shape)
print("Fișierele sunt în:", OUT)
