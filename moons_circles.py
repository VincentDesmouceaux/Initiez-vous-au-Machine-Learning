from sklearn import datasets
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def evaluate_dataset(name, X, y):
    print("\n" + "=" * 60)
    print(f"DATASET : {name}")
    print("=" * 60)

    # Transformation en DataFrame pour visualiser
    df = pd.DataFrame(X, columns=["variable_1", "variable_2"])
    df["target"] = y

    print("\nAperçu des données :")
    print(df.head())

    print("\nRépartition des classes :")
    print(df["target"].value_counts())

    print("\nDimensions du dataset :")
    print(df.shape)

    # Séparation train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Modèle de régression logistique
    clf = LogisticRegression(random_state=42)

    # Entraînement
    clf.fit(X_train, y_train)

    # Prédictions
    y_pred = clf.predict(X_test)

    # Évaluation
    print("\nAccuracy :")
    print(accuracy_score(y_test, y_pred))

    print("\nMatrice de confusion :")
    print(confusion_matrix(y_test, y_pred))

    print("\nRapport de classification :")
    print(classification_report(y_test, y_pred))

    print("\nCoefficients du modèle :")
    print(clf.coef_)

    print("\nIntercept :")
    print(clf.intercept_)

    # Visualisation des points
    plt.figure()
    plt.scatter(X[:, 0], X[:, 1], c=y)
    plt.title(f"Nuage de points - {name}")
    plt.xlabel("variable_1")
    plt.ylabel("variable_2")
    plt.show()

    # Visualisation de la frontière de décision
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 300),
        np.linspace(y_min, y_max, 300)
    )

    grid = np.c_[xx.ravel(), yy.ravel()]
    Z = clf.predict(grid)
    Z = Z.reshape(xx.shape)

    plt.figure()
    plt.contourf(xx, yy, Z, alpha=0.3)
    plt.scatter(X[:, 0], X[:, 1], c=y)
    plt.title(f"Frontière de décision - {name}")
    plt.xlabel("variable_1")
    plt.ylabel("variable_2")
    plt.show()


# Nombre d'échantillons
n_samples = 1000

# Dataset en forme de lunes
X_moons, y_moons = datasets.make_moons(
    n_samples=n_samples,
    noise=0.05,
    random_state=42
)

# Dataset en forme de cercles
X_circles, y_circles = datasets.make_circles(
    n_samples=n_samples,
    factor=0.5,
    noise=0.05,
    random_state=42
)

# Évaluation des deux datasets
evaluate_dataset("make_moons", X_moons, y_moons)
evaluate_dataset("make_circles", X_circles, y_circles)