import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib

from preprocess import load_data, clean_data

# charger données
df = load_data("../data/diabetes.csv")
df = clean_data(df)

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# modèle
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# évaluation
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# sauvegarde
joblib.dump(model, "../model/model.pkl")