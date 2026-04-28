#import streamlit as st
#import pandas as pd
#import joblib

#st.title("💰 Fraud Detection Dashboard")

# Upload CSV
#file = st.file_uploader("Upload transaction data", type=["csv"])

#if file:
   # df = pd.read_csv(file)
   # st.write("Data preview:", df.head())

    # Fake model (à remplacer par ton modèle sauvegardé)
   # st.write("Running prediction...")

  #  st.success("Fraud detection completed")

   # st.write("⚠️ This is a demo dashboard")

###################

import streamlit as st
import pandas as pd
#import os
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve

# Protection pour éviter crash

#model_path = "model/fraud_model.pkl"

#if not os.path.exists(model_path):
    #st.error("Model not found. Please train the model first.")
    #st.stop()

#model = joblib.load(model_path)


# Charger modèle
model = joblib.load("model/fraud_model.pkl")

st.set_page_config(page_title="Fraud Detection", layout="wide")

st.title("💰 Fraud Detection Dashboard - EDA (Exploratory Data Analysis)")

# Upload fichier
file = st.file_uploader("Upload transaction dataset", type=["csv"])

if file:
    df = pd.read_csv(file)

    st.subheader("📊 Data Preview")
    st.write(df.head())

    if "Class" in df.columns:
        X = df.drop("Class", axis=1)
        y = df["Class"]

        # Prédictions
        y_pred = model.predict(X)
        y_proba = model.predict_proba(X)[:,1]

        # Résultats
        st.subheader("📈 Predictions Summary")
        st.write(pd.Series(y_pred).value_counts())

        # Confusion Matrix
        st.subheader("🔍 Confusion Matrix")
        cm = confusion_matrix(y, y_pred)

        fig, ax = plt.subplots()
        ax.imshow(cm, cmap="Blues")
        ax.set_title("Confusion Matrix")
        st.pyplot(fig)

        # ROC Curve
        st.subheader("📉 ROC Curve")
        fpr, tpr, _ = roc_curve(y, y_proba)

        fig2, ax2 = plt.subplots()
        ax2.plot(fpr, tpr)
        ax2.set_xlabel("False Positive Rate")
        ax2.set_ylabel("True Positive Rate")
        ax2.set_title("ROC Curve")
        st.pyplot(fig2)

    else:
        st.warning("Dataset must contain 'Class' column for evaluation")