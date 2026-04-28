import streamlit as st
from transformers import pipeline

st.set_page_config(page_title="NLP App", layout="centered")

st.title("💬 Sentiment Analysis (BERT)")

classifier = pipeline("sentiment-analysis")

text = st.text_area("Enter a review")

if st.button("Analyze"):
    result = classifier(text)[0]
    
    label = result['label']
    score = result['score']
    
    if label == "POSITIVE":
        st.success(f"Positive 😊 ({score:.2f})")
    else:
        st.error(f"Negative 😠 ({score:.2f})")