import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

filename = "https://raw.githubusercontent.com/OpenClassrooms-Student-Center/8063076-Initiez-vous-au-Machine-Learning/master/data/palmer_penguins.csv"

data = pd.read_csv(filename)

# Supprimer les lignes avec des valeurs manquantes
data.dropna(inplace=True)

# Transformer la variable cible sex en numérique
# male = 0
# female = 1
data["sex"] = data["sex"].map({
    "male": 0,
    "female": 1
}).astype(int)

print("Répartition des classes :")
print(data["sex"].value_counts())

# Variables explicatives
X = data[[
    "bill_length_mm",
    "bill_depth_mm",
    "flipper_length_mm",
    "body_mass_g"
]]

# Variable cible
y = data["sex"]

# Séparation train/test
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Normalisation
scaler = MinMaxScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Modèle
clf = LogisticRegression(random_state=42)

# Entraînement
clf.fit(X_train_scaled, y_train)

# Prédictions
y_pred = clf.predict(X_test_scaled)

# Évaluation
print("\nAccuracy :")
print(accuracy_score(y_test, y_pred))

print("\nMatrice de confusion :")
print(confusion_matrix(y_test, y_pred))

print("\nRapport de classification :")
print(classification_report(y_test, y_pred, target_names=["male", "female"]))