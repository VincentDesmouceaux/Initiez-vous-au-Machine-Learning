import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    roc_auc_score,
    confusion_matrix,
    classification_report,
    accuracy_score,
    balanced_accuracy_score
)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


# ============================================================
# 1. Chargement du dataset
# ============================================================

filename = "https://raw.githubusercontent.com/OpenClassrooms-Student-Center/8063076-Initiez-vous-au-Machine-Learning/master/data/paris-arbres-numerical-2023-09-10.csv"

data = pd.read_csv(filename)

print("\n============================================================")
print("APERÇU DU DATASET")
print("============================================================")
print(data.head())

print("\n============================================================")
print("INFORMATIONS DU DATASET")
print("============================================================")
print(data.info())


# ============================================================
# 2. Sélection des variables
# ============================================================

features = [
    "domanialite",
    "arrondissement",
    "libelle_francais",
    "genre",
    "espece",
    "circonference_cm",
    "hauteur_m"
]

target = "stade_de_developpement"

df = data[features + [target]].copy()

# On supprime les lignes où la target est manquante
df = df.dropna(subset=[target])

X = df[features]
y = df[target]

print("\n============================================================")
print("RÉPARTITION DE LA VARIABLE CIBLE")
print("============================================================")
print(y.value_counts().sort_index())


# ============================================================
# 3. Définition des colonnes
# ============================================================

categorical_features = [
    "domanialite",
    "arrondissement",
    "libelle_francais",
    "genre",
    "espece"
]

numerical_features = [
    "circonference_cm",
    "hauteur_m"
]


# ============================================================
# 4. Prétraitement
# ============================================================

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

numerical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", categorical_transformer, categorical_features),
        ("numerical", numerical_transformer, numerical_features)
    ]
)


# ============================================================
# 5. Split train / test
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    train_size=0.8,
    random_state=808,
    stratify=y
)

print("\n============================================================")
print("DIMENSIONS")
print("============================================================")
print("X_train :", X_train.shape)
print("X_test  :", X_test.shape)
print("y_train :", y_train.shape)
print("y_test  :", y_test.shape)


# ============================================================
# 6. Pipeline avec arbre de décision
# ============================================================

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", DecisionTreeClassifier(random_state=808))
    ]
)


# ============================================================
# 7. Recherche des meilleurs paramètres
# ============================================================

param_grid = {
    "model__max_depth": [3, 4, 5, 6, 8, 10, None],
    "model__min_samples_leaf": [20, 50, 100, 200],
    "model__min_samples_split": [50, 100, 200],
    "model__criterion": ["gini", "entropy"],
    "model__class_weight": [None, "balanced"]
}

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="f1_weighted",
    cv=3,
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_

print("\n============================================================")
print("MEILLEURS PARAMÈTRES")
print("============================================================")
print(grid_search.best_params_)

print("\nMeilleur score CV :", round(grid_search.best_score_, 4))


# ============================================================
# 8. Prédictions
# ============================================================

y_train_pred = best_model.predict(X_train)
y_test_pred = best_model.predict(X_test)

y_train_proba = best_model.predict_proba(X_train)
y_test_proba = best_model.predict_proba(X_test)

classes = best_model.named_steps["model"].classes_


# ============================================================
# 9. Évaluation AUC
# ============================================================

train_auc = roc_auc_score(
    y_train,
    y_train_proba,
    labels=classes,
    multi_class="ovr",
    average="weighted"
)

test_auc = roc_auc_score(
    y_test,
    y_test_proba,
    labels=classes,
    multi_class="ovr",
    average="weighted"
)

print("\n============================================================")
print("AUC")
print("============================================================")
print("Train AUC :", round(train_auc, 4))
print("Test AUC  :", round(test_auc, 4))


# ============================================================
# 10. Accuracy et balanced accuracy
# ============================================================

train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)

train_balanced_accuracy = balanced_accuracy_score(y_train, y_train_pred)
test_balanced_accuracy = balanced_accuracy_score(y_test, y_test_pred)

print("\n============================================================")
print("ACCURACY")
print("============================================================")
print("Train accuracy :", round(train_accuracy, 4))
print("Test accuracy  :", round(test_accuracy, 4))

print("\nTrain balanced accuracy :", round(train_balanced_accuracy, 4))
print("Test balanced accuracy  :", round(test_balanced_accuracy, 4))


# ============================================================
# 11. Matrice de confusion
# ============================================================

print("\n============================================================")
print("MATRICE DE CONFUSION - TEST")
print("============================================================")

cm = confusion_matrix(y_test, y_test_pred, labels=classes)

cm_df = pd.DataFrame(
    cm,
    index=[f"Réel {classe}" for classe in classes],
    columns=[f"Prédit {classe}" for classe in classes]
)

print(cm_df)


# ============================================================
# 12. Rapport de classification
# ============================================================

print("\n============================================================")
print("RAPPORT DE CLASSIFICATION - TEST")
print("============================================================")

print(
    classification_report(
        y_test,
        y_test_pred,
        labels=classes,
        zero_division=0
    )
)


# ============================================================
# 13. Importance des variables
# ============================================================

print("\n============================================================")
print("IMPORTANCE DES VARIABLES")
print("============================================================")

try:
    feature_names = best_model.named_steps["preprocessor"].get_feature_names_out()
    importances = best_model.named_steps["model"].feature_importances_

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": importances
        }
    ).sort_values(by="importance", ascending=False)

    print(importance_df.head(20))

except Exception as error:
    print("Impossible d'afficher les importances :", error)


# ============================================================
# 14. Conclusion automatique
# ============================================================

print("\n============================================================")
print("CONCLUSION")
print("============================================================")

print(f"""
Le modèle a été amélioré en utilisant un pipeline complet avec prétraitement,
imputation des valeurs manquantes, encodage des variables catégorielles et
recherche automatique des meilleurs hyperparamètres.

AUC train : {round(train_auc, 4)}
AUC test  : {round(test_auc, 4)}

Accuracy test : {round(test_accuracy, 4)}
Balanced accuracy test : {round(test_balanced_accuracy, 4)}

La balanced accuracy est importante ici, car les classes ne sont pas toutes
également représentées. Elle donne une vision plus juste de la performance
sur les différentes classes de stade de développement.
""")