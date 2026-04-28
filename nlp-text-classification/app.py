import streamlit as st
import joblib
import numpy as np

# Charger modèle + vectorizer
model = joblib.load("model/model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")

# Configuration page
st.set_page_config(page_title="Sentiment Analysis", layout="centered")

# Titre
st.title("💬 Sentiment Analysis App")
st.write("Enter a text to analyze its sentiment")

# Input utilisateur
text = st.text_area("✍️ Your text here:")

# Bouton
if st.button("Analyze"):

    if text.strip() == "":
        st.warning("Please enter some text")
    else:
        # Transformation du texte
        vec = vectorizer.transform([text])

        # Prédiction
        prediction = model.predict(vec)[0]

        # Probabilités
        proba = model.predict_proba(vec)
        confidence = np.max(proba)

        # Affichage résultat
        st.subheader("Result:")

        if prediction == "positive":
            st.success(f"✅ Positive 😊")
        else:
            st.error(f"❌ Negative 😠")

        # Affichage confiance
        st.write(f"Confidence: {confidence:.2f}")

        # Barre visuelle (pro)
        st.progress(int(confidence * 100))

        # Détails techniques (bonus)
        st.subheader("Details:")
        st.write("Probability distribution:")
        st.write(proba)