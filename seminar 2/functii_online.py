import pandas as np_pandas


def nan_replace_df(tabel):
    """Înlocuiește valorile lipsă numerice cu media coloanei, restul cu moda."""
    for coloana in tabel.columns:
        if tabel[coloana].isna().any():
            if tabel[coloana].dtype.kind in "biufc":
                tabel[coloana].fillna(tabel[coloana].mean(), inplace=True)
            else:
                tabel[coloana].fillna(tabel[coloana].mode().iloc[0], inplace=True)
    return tabel


def salvare_matrice(x, index_linie, index_coloana, fisier):
    """Salvează o matrice NumPy într-un CSV păstrând numele liniilor și coloanelor."""
    import pandas as pd
    matrice = pd.DataFrame(x, index=index_linie, columns=index_coloana)
    matrice.to_csv(fisier)
    return matrice
