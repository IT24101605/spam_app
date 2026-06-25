import streamlit as st
import joblib
import re
import string

# Load model
model = joblib.load("spam_classifier.pkl")
vectorizer = joblib.load("count_vectorizer.pkl")


def clean_text(text):
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(
        str.maketrans('', '', string.punctuation)
    )
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


st.title("📩 Spam Message Detector")

st.write(
    "Enter any SMS or text message and the model will classify it."
)

message = st.text_area(
    "Enter Message",
    height=150
)

if st.button("Detect"):

    cleaned = clean_text(message)

    vector = vectorizer.transform([cleaned])

    prediction = model.predict(vector)[0]

    if prediction == 1:
        st.error("🚨 Spam Message")
    else:
        st.success("✅ Ham Message")