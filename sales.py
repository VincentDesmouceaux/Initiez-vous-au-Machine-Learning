import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error, r2_score


# 1. Chargement des données
df = pd.read_csv(
    "https://raw.githubusercontent.com/OpenClassrooms-Student-Center/8063076-Initiez-vous-au-Machine-Learning/master/data/advertising.csv"
)

# 2. Exploration rapide
print("Aperçu des données :")
print(df.head())

print("\nStatistiques descriptives :")
print(df.describe())

print("\nColonnes disponibles :")
print(df.columns)


# 3. Visualisation des relations
sns.regplot(data=df, x="tv", y="ventes")
plt.show()

sns.regplot(data=df, x="radio", y="ventes")
plt.show()

sns.regplot(data=df, x="journaux", y="ventes")
plt.show()


# 4. Préparation des variables
X = df[["tv", "radio", "journaux"]]
y = df["ventes"]


# 5. Séparation train/test
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# 6. Création et entraînement du modèle
reg = LinearRegression()
reg.fit(X_train, y_train)


# 7. Prédictions
y_pred_test = reg.predict(X_test)


# 8. Évaluation du modèle
rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
mape = mean_absolute_percentage_error(y_test, y_pred_test)
r2 = r2_score(y_test, y_pred_test)

print("\nÉvaluation du modèle :")
print("RMSE :", rmse)
print("MAPE :", mape)
print("R² :", r2)


# 9. Coefficients du modèle
coefficients = pd.DataFrame({
    "variable": X.columns,
    "coefficient": reg.coef_
})

print("\nCoefficients du modèle :")
print(coefficients)

print("\nIntercept :", reg.intercept_)