import pandas as pd
import numpy as np

# ============================================================
# 1. Chargement du dataset
# ============================================================

dataset_url = "https://raw.githubusercontent.com/OpenClassrooms-Student-Center/8063076-Initiez-vous-au-Machine-Learning/master/data/paris-arbres-clean-2023-09-10.csv"

data = pd.read_csv(
    dataset_url,
    dtype={
        "idbase": str,
        "numero": str
    },
    engine="python"
)

df = data.copy()

print("\n============================================================")
print("APERÇU DU DATASET")
print("============================================================")
print(df.head())

print("\n============================================================")
print("INFOS DU DATASET")
print("============================================================")
print(df.info())

print("\nDimensions du dataset :", df.shape)


# ============================================================
# 2. Analyse des espèces principales
# ============================================================

print("\n============================================================")
print("PRINCIPALES ESPÈCES")
print("============================================================")

print(df["libelle_francais"].value_counts().head(10))


# ============================================================
# 3. Analyse des valeurs nulles au sens 0
# ============================================================

print("\n============================================================")
print("VALEURS ÉGALES À 0 SUR TOUT LE DATASET")
print("============================================================")

nb_lignes = df.shape[0]

hauteur_zero = (df["hauteur_m"] == 0).sum()
circonference_zero = (df["circonference_cm"] == 0).sum()

print("Hauteurs égales à 0 :", hauteur_zero)
print("Pourcentage :", round(hauteur_zero / nb_lignes * 100, 2), "%")

print("Circonférences égales à 0 :", circonference_zero)
print("Pourcentage :", round(circonference_zero / nb_lignes * 100, 2), "%")


# ============================================================
# 4. Analyse spécifique des platanes
# ============================================================

print("\n============================================================")
print("ANALYSE DES PLATANES")
print("============================================================")

platanes = df[df["libelle_francais"] == "Platane"]

print("Nombre de platanes :", platanes.shape[0])
print("Platanes avec hauteur égale à 0 :", (platanes["hauteur_m"] == 0).sum())
print("Platanes avec circonférence égale à 0 :", (platanes["circonference_cm"] == 0).sum())

print("\nStatistiques des platanes avant nettoyage :")
print(platanes[["hauteur_m", "circonference_cm"]].describe())


# ============================================================
# 5. Analyse des valeurs à 0 par espèce principale
# ============================================================

print("\n============================================================")
print("VALEURS À 0 PAR ESPÈCE PRINCIPALE")
print("============================================================")

principales_especes = df["libelle_francais"].value_counts().head(10).index

for espece in principales_especes:
    sous_df = df[df["libelle_francais"] == espece]

    nb_total = sous_df.shape[0]
    nb_hauteur_zero = (sous_df["hauteur_m"] == 0).sum()
    nb_circonference_zero = (sous_df["circonference_cm"] == 0).sum()

    print("\nEspèce :", espece)
    print("Nombre total :", nb_total)
    print(
        "Hauteurs à 0 :",
        nb_hauteur_zero,
        "-",
        round(nb_hauteur_zero / nb_total * 100, 2),
        "%"
    )
    print(
        "Circonférences à 0 :",
        nb_circonference_zero,
        "-",
        round(nb_circonference_zero / nb_total * 100, 2),
        "%"
    )


# ============================================================
# 6. Création d'un dataset nettoyé
# ============================================================

df_clean = df.copy()

# Les valeurs 0 sont considérées comme des valeurs manquantes déguisées
df_clean.loc[df_clean["hauteur_m"] == 0, "hauteur_m"] = np.nan
df_clean.loc[df_clean["circonference_cm"] == 0, "circonference_cm"] = np.nan

print("\n============================================================")
print("APRÈS TRANSFORMATION DES 0 EN NaN")
print("============================================================")

print("Hauteurs manquantes :", df_clean["hauteur_m"].isna().sum())
print("Circonférences manquantes :", df_clean["circonference_cm"].isna().sum())


# ============================================================
# 7. Imputation par médiane de l'espèce
# ============================================================

df_clean["hauteur_m"] = df_clean.groupby("libelle_francais")["hauteur_m"].transform(
    lambda colonne: colonne.fillna(colonne.median())
)

df_clean["circonference_cm"] = df_clean.groupby("libelle_francais")["circonference_cm"].transform(
    lambda colonne: colonne.fillna(colonne.median())
)

# Sécurité : certaines espèces rares peuvent encore avoir des NaN
df_clean["hauteur_m"] = df_clean["hauteur_m"].fillna(df_clean["hauteur_m"].median())
df_clean["circonference_cm"] = df_clean["circonference_cm"].fillna(df_clean["circonference_cm"].median())

print("\n============================================================")
print("APRÈS IMPUTATION PAR MÉDIANE DE L'ESPÈCE")
print("============================================================")

print("Hauteurs manquantes restantes :", df_clean["hauteur_m"].isna().sum())
print("Circonférences manquantes restantes :", df_clean["circonference_cm"].isna().sum())

print("Hauteurs égales à 0 restantes :", (df_clean["hauteur_m"] == 0).sum())
print("Circonférences égales à 0 restantes :", (df_clean["circonference_cm"] == 0).sum())


# ============================================================
# 8. Détection des outliers avec la méthode IQR
# ============================================================

def detect_outliers_iqr(dataframe, column):
    q1 = dataframe[column].quantile(0.25)
    q3 = dataframe[column].quantile(0.75)
    iqr = q3 - q1

    limite_basse = q1 - 1.5 * iqr
    limite_haute = q3 + 1.5 * iqr

    outliers = dataframe[
        (dataframe[column] < limite_basse) |
        (dataframe[column] > limite_haute)
    ]

    return outliers, limite_basse, limite_haute


print("\n============================================================")
print("OUTLIERS PAR ESPÈCE PRINCIPALE")
print("============================================================")

for espece in principales_especes:
    sous_df = df_clean[df_clean["libelle_francais"] == espece]

    outliers_hauteur, bas_h, haut_h = detect_outliers_iqr(sous_df, "hauteur_m")
    outliers_circonference, bas_c, haut_c = detect_outliers_iqr(sous_df, "circonference_cm")

    print("\nEspèce :", espece)
    print("Outliers hauteur :", outliers_hauteur.shape[0])
    print("Limite basse hauteur :", round(bas_h, 2))
    print("Limite haute hauteur :", round(haut_h, 2))

    print("Outliers circonférence :", outliers_circonference.shape[0])
    print("Limite basse circonférence :", round(bas_c, 2))
    print("Limite haute circonférence :", round(haut_c, 2))


# ============================================================
# 9. Traitement des outliers par plafonnement
# ============================================================

def cap_outliers_by_species(dataframe, column, group_col="libelle_francais"):
    dataframe = dataframe.copy()

    for espece in dataframe[group_col].dropna().unique():
        mask = dataframe[group_col] == espece
        valeurs = dataframe.loc[mask, column]

        q1 = valeurs.quantile(0.25)
        q3 = valeurs.quantile(0.75)
        iqr = q3 - q1

        limite_basse = q1 - 1.5 * iqr
        limite_haute = q3 + 1.5 * iqr

        dataframe.loc[mask, column] = valeurs.clip(
            lower=limite_basse,
            upper=limite_haute
        )

    return dataframe


df_clean = cap_outliers_by_species(df_clean, "hauteur_m")
df_clean = cap_outliers_by_species(df_clean, "circonference_cm")


# ============================================================
# 10. Vérification finale
# ============================================================

print("\n============================================================")
print("VÉRIFICATION FINALE APRÈS NETTOYAGE")
print("============================================================")

print("Dimensions du dataset nettoyé :", df_clean.shape)

print("\nValeurs manquantes restantes :")
print(df_clean[["hauteur_m", "circonference_cm"]].isna().sum())

print("\nValeurs égales à 0 restantes :")
print("Hauteurs égales à 0 :", (df_clean["hauteur_m"] == 0).sum())
print("Circonférences égales à 0 :", (df_clean["circonference_cm"] == 0).sum())

print("\nStatistiques finales :")
print(df_clean[["hauteur_m", "circonference_cm"]].describe())


# ============================================================
# 11. Comparaison avant / après pour les platanes
# ============================================================

print("\n============================================================")
print("COMPARAISON DES PLATANES AVANT / APRÈS")
print("============================================================")

platanes_clean = df_clean[df_clean["libelle_francais"] == "Platane"]

print("\nAvant nettoyage :")
print(platanes[["hauteur_m", "circonference_cm"]].describe())

print("\nAprès nettoyage :")
print(platanes_clean[["hauteur_m", "circonference_cm"]].describe())


# ============================================================
# 12. Sauvegarde du dataset nettoyé
# ============================================================

output_file = "paris_arbres_cleaned.csv"

df_clean.to_csv(output_file, index=False)

print("\n============================================================")
print("SAUVEGARDE")
print("============================================================")
print("Dataset nettoyé sauvegardé dans :", output_file)


# ============================================================
# 13. Conclusion automatique
# ============================================================

print("\n============================================================")
print("CONCLUSION")
print("============================================================")

print("""
Les valeurs égales à 0 pour la hauteur et la circonférence ont été considérées
comme des valeurs manquantes déguisées, car elles ne correspondent pas à des
mesures réalistes pour des arbres recensés.

Ces valeurs ont d'abord été remplacées par NaN, puis imputées avec la médiane
de leur espèce. Ce choix permet de remplacer chaque valeur manquante par une
valeur représentative d'arbres similaires.

Les outliers ont ensuite été détectés avec la méthode IQR, puis traités par
plafonnement espèce par espèce afin de limiter leur influence sans supprimer
trop d'observations.
""")