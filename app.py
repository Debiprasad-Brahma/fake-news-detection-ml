import streamlit as st
import pickle
import string
import nltk

from nltk.corpus import stopwords

# Download stopwords
nltk.download('stopwords')

# --------------------------------------------------
# LOAD SAVED MODELS
# --------------------------------------------------

with open("lr_model.pkl", "rb") as file:
    lr_model = pickle.load(file)

with open("nb_model.pkl", "rb") as file:
    nb_model = pickle.load(file)

with open("rf_model.pkl", "rb") as file:
    rf_model = pickle.load(file)

with open("tfidf_vectorizer.pkl", "rb") as file:
    tfidf = pickle.load(file)

# --------------------------------------------------
# TEXT CLEANING
# --------------------------------------------------

stop_words = set(stopwords.words('english'))

def clean_text(text):

    text = str(text).lower()

    text = text.translate(
        str.maketrans('', '', string.punctuation)
    )

    words = text.split()

    words = [
        word for word in words
        if word not in stop_words
    ]

    return " ".join(words)

# --------------------------------------------------
# STREAMLIT UI
# --------------------------------------------------

st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="centered"
)

st.title("📰 Fake News Detection System")

st.write(
    "Compare predictions from Logistic Regression, "
    "Naive Bayes, and Random Forest."
)

# --------------------------------------------------
# USER INPUT
# --------------------------------------------------

news = st.text_area(
    "Enter News Article",
    height=200,
    placeholder="Paste your news article here..."
)

# --------------------------------------------------
# PREDICT BUTTON
# --------------------------------------------------

if st.button("Predict"):

    if news.strip() == "":
        st.warning("Please enter some news text.")

    else:

        # Clean text
        cleaned_news = clean_text(news)

        # TF-IDF transform
        vectorized_news = tfidf.transform([cleaned_news])

        st.subheader("📊 Prediction Results")

        # --------------------------------------------------
        # Logistic Regression
        # --------------------------------------------------

        lr_prediction = lr_model.predict(vectorized_news)[0]
        lr_probability = lr_model.predict_proba(vectorized_news)

        if lr_prediction == 1:
            st.success(
                f"Logistic Regression : REAL NEWS "
                f"({lr_probability[0][1] * 100:.2f}% confidence)"
            )
        else:
            st.error(
                f"Logistic Regression : FAKE NEWS "
                f"({lr_probability[0][0] * 100:.2f}% confidence)"
            )

        # --------------------------------------------------
        # Naive Bayes
        # --------------------------------------------------

        nb_prediction = nb_model.predict(vectorized_news)[0]
        nb_probability = nb_model.predict_proba(vectorized_news)

        if nb_prediction == 1:
            st.success(
                f"Naive Bayes : REAL NEWS "
                f"({nb_probability[0][1] * 100:.2f}% confidence)"
            )
        else:
            st.error(
                f"Naive Bayes : FAKE NEWS "
                f"({nb_probability[0][0] * 100:.2f}% confidence)"
            )

        # --------------------------------------------------
        # Random Forest
        # --------------------------------------------------

        rf_prediction = rf_model.predict(vectorized_news)[0]
        rf_probability = rf_model.predict_proba(vectorized_news)

        if rf_prediction == 1:
            st.success(
                f"Random Forest : REAL NEWS "
                f"({rf_probability[0][1] * 100:.2f}% confidence)"
            )
        else:
            st.error(
                f"Random Forest : FAKE NEWS "
                f"({rf_probability[0][0] * 100:.2f}% confidence)"
            )