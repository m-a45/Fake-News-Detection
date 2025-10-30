import streamlit as st
import joblib

# Load trained model and vectorizer
model = joblib.load("mlp_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

st.set_page_config(page_title="Fake News Detector", layout="centered")

st.title("📰 Fake News Detection App")
st.markdown("This app uses a Multi-Layer Perceptron (MLP) model to detect whether a news article is **Fake** or **Real**.")

news_input = st.text_area("Enter the news article content here:", height=250)

if st.button("Detect"):
    if news_input.strip() == "":
        st.warning("Please enter some news text.")
    else:
        from predict import predict_news
        result = predict_news(news_input, tfidf, model)
        if result == "Real":
            st.success("✅ The news is classified as **REAL**.")
        else:
            st.error("🚨 The news is classified as **FAKE**.")
