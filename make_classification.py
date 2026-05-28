from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import pandas as pd

# Génération du dataset
X, y = make_classification(
    n_samples=1000,        # 1 000 échantillons
    n_features=3,          # 3 variables explicatives
    n_informative=2,       # 2 variables réellement utiles
    n_redundant=0,         # 0 variable redondante
    n_classes=2,           # classification binaire
    random_state=42
)

# Transformation en DataFrame pour mieux visualiser
df = pd.DataFrame(X, columns=["variable_1", "variable_2", "variable_3"])
df["target"] = y

print(df.head())
print(df["target"].value_counts())
print(df.shape)

# Création du modèle
clf = LogisticRegression(random_state=42)

# Entraînement sur tout le dataset
clf.fit(X, y)

# Prédiction sur tout le dataset
y_pred = clf.predict(X)

# Performance du modèle
print("\nAccuracy :")
print(accuracy_score(y, y_pred))

print("\nMatrice de confusion :")
print(confusion_matrix(y, y_pred))

print("\nRapport de classification :")
print(classification_report(y, y_pred))

print("\nCoefficients du modèle :")
print(clf.coef_)

print("\nIntercept :")
print(clf.intercept_)