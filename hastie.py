import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import log_loss


print("============================================================", flush=True)
print("DÉBUT DU SCRIPT", flush=True)
print("============================================================", flush=True)


# ============================================================
# 1. Chargement des données
# ============================================================

print("\n1. Chargement du dataset...", flush=True)

filename = "https://raw.githubusercontent.com/OpenClassrooms-Student-Center/8063076-Initiez-vous-au-Machine-Learning/master/data/paris-arbres-numerical-2023-09-10.csv"

data = pd.read_csv(filename)

print("Dataset chargé avec succès.", flush=True)
print("Dimensions du dataset :", data.shape, flush=True)
print("\nAperçu des données :", flush=True)
print(data.head(), flush=True)


# ============================================================
# 2. Création de X et y
# ============================================================

print("\n2. Création de X et y...", flush=True)

X = data[
    [
        "domanialite",
        "arrondissement",
        "libelle_francais",
        "genre",
        "espece",
        "circonference_cm",
        "hauteur_m",
    ]
]

y = data["stade_de_developpement"].values

print("X créé :", X.shape, flush=True)
print("y créé :", y.shape, flush=True)

print("\nRépartition des classes :", flush=True)
print(pd.Series(y).value_counts().sort_index(), flush=True)


# ============================================================
# 3. Découpage train / test
# ============================================================

print("\n3. Découpage train / test...", flush=True)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    train_size=0.8,
    random_state=808,
    stratify=y
)

print("Découpage terminé.", flush=True)
print("X_train :", X_train.shape, flush=True)
print("X_test  :", X_test.shape, flush=True)
print("y_train :", y_train.shape, flush=True)
print("y_test  :", y_test.shape, flush=True)


# ============================================================
# 4. Test de plusieurs learning rates
# ============================================================

print("\n4. Début de l'entraînement des modèles Gradient Boosting...", flush=True)

learning_rates = [1, 0.6, 0.3, 0.1]

plt.figure(figsize=(10, 6))

for lr in learning_rates:

    print("\n------------------------------------------------------------", flush=True)
    print(f"Entraînement avec learning_rate = {lr}", flush=True)
    print("------------------------------------------------------------", flush=True)

    clf = GradientBoostingClassifier(
        n_estimators=500,
        max_depth=2,
        random_state=8,
        learning_rate=lr,
        verbose=1
    )

    print("Début du fit()...", flush=True)
    clf.fit(X_train, y_train)
    print("Fit terminé.", flush=True)

    print("Calcul de la log loss à chaque étape...", flush=True)

    scores = np.zeros((clf.n_estimators,), dtype=np.float64)

    for i, y_proba in enumerate(clf.staged_predict_proba(X_test)):
        scores[i] = log_loss(
            y_test,
            y_proba,
            labels=clf.classes_
        )

        if (i + 1) % 50 == 0:
            print(
                f"learning_rate={lr} | arbre {i + 1}/500 | log_loss={scores[i]:.4f}",
                flush=True
            )

    best_iteration = np.argmin(scores) + 1
    best_score = np.min(scores)

    print(f"Meilleure itération pour learning_rate={lr} : {best_iteration}", flush=True)
    print(f"Meilleure log_loss : {best_score:.4f}", flush=True)

    plt.plot(
        np.arange(1, clf.n_estimators + 1),
        scores,
        label=f"learning_rate = {lr}"
    )


# ============================================================
# 5. Affichage et sauvegarde du graphique
# ============================================================

print("\n5. Création du graphique...", flush=True)

plt.xlabel("Nombre d'arbres")
plt.ylabel("Log loss")
plt.title("Évolution de la log loss selon le learning rate")
plt.legend()
plt.grid(True)

output_graph = "gradient_boosting_learning_rate.png"
plt.savefig(output_graph, dpi=300)

print(f"Graphique sauvegardé dans : {output_graph}", flush=True)

plt.show()

print("\n============================================================", flush=True)
print("FIN DU SCRIPT", flush=True)
print("============================================================", flush=True)