from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

# 1. Charger le dataset Iris
iris = load_iris()

X = iris.data
y = iris.target

print("Nom des variables explicatives :")
print(iris.feature_names)

print("\nNom des classes :")
print(iris.target_names)

print("\nTaille de X :", X.shape)
print("Taille de y :", y.shape)


# 2. Séparer les données en train/test
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# 3. Créer le modèle
# StandardScaler normalise les données
# LogisticRegression entraîne le modèle de classification
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=808)
)


# 4. Entraîner le modèle
model.fit(X_train, y_train)


# 5. Faire les prédictions
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)


# 6. Évaluer le modèle
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy :", accuracy)

print("\nMatrice de confusion :")
print(confusion_matrix(y_test, y_pred))

print("\nRapport de classification :")
print(classification_report(y_test, y_pred, target_names=iris.target_names))


# 7. ROC AUC pour classification multiclasse
roc_auc = roc_auc_score(
    y_test,
    y_pred_proba,
    multi_class="ovr"
)

print("ROC AUC :", roc_auc)


# 8. Tester une prédiction individuelle
index = 0

print("\nExemple de prédiction :")
print("Vraie classe :", iris.target_names[y_test[index]])
print("Classe prédite :", iris.target_names[y_pred[index]])
print("Probabilités :", y_pred_proba[index])

# Le modèle apprend très bien à reconnaître les fleurs Iris.
# La classe setosa est très facile à distinguer.
# Les classes versicolor et virginica sont plus proches, donc elles peuvent être confondues