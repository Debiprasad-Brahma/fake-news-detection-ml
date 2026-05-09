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
# STREAMLIT PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="TruthLens AI",
    page_icon="📰",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

/* Main Background */

.stApp {
    background: linear-gradient(
        135deg,
        #0f0c29,
        #302b63,
        #24243e
    );
    background-size: 400% 400%;
    animation: gradient 15s ease infinite;
    color: white;
}

/* Background Animation */

@keyframes gradient {
    0% {
        background-position: 0% 50%;
    }
    50% {
        background-position: 100% 50%;
    }
    100% {
        background-position: 0% 50%;
    }
}

/* Title */

.main-title {
    text-align: center;
    font-size: 65px;
    font-weight: 800;
    color: white;
    margin-top: 20px;
    margin-bottom: 10px;
}

/* Subtitle */

.subtitle {
    text-align: center;
    font-size: 22px;
    color: #d1d1d1;
    margin-bottom: 40px;
}

/* Text Area */

.stTextArea textarea {
    background-color: rgba(255,255,255,0.08);
    color: white;
    border-radius: 18px;
    border: 2px solid rgba(255,255,255,0.2);
    padding: 20px;
    font-size: 18px;
    backdrop-filter: blur(10px);
}

/* Predict Button */

.stButton button {
    width: 100%;
    height: 60px;
    border: none;
    border-radius: 15px;
    background: linear-gradient(
        to right,
        #00dbde,
        #fc00ff
    );
    color: white;
    font-size: 22px;
    font-weight: bold;
    transition: 0.3s;
    box-shadow: 0px 0px 20px rgba(255,255,255,0.2);
}

/* Button Hover */

.stButton button:hover {
    transform: scale(1.03);
    box-shadow: 0px 0px 30px rgba(255,255,255,0.4);
}

/* Prediction Cards */

.result-card {
    padding: 25px;
    border-radius: 20px;
    text-align: center;
    color: white;
    font-size: 20px;
    font-weight: bold;
    margin-top: 20px;
    backdrop-filter: blur(12px);
    box-shadow: 0px 8px 32px rgba(0,0,0,0.3);
}

/* Real News */

.real-card {
    background: linear-gradient(
        135deg,
        rgba(0,255,150,0.3),
        rgba(0,200,255,0.3)
    );
    border: 1px solid rgba(255,255,255,0.2);
}

/* Fake News */

.fake-card {
    background: linear-gradient(
        135deg,
        rgba(255,0,120,0.3),
        rgba(120,0,255,0.3)
    );
    border: 1px solid rgba(255,255,255,0.2);
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    """
    <div class="main-title">
        📰 TruthLens AI
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="subtitle">
        Fake News Detection using Machine Learning
    </div>
    """,
    unsafe_allow_html=True
)

# --------------------------------------------------
# INPUT BOX
# --------------------------------------------------

news = st.text_area(
    "Enter News Article",
    height=250,
    placeholder="Paste your news article here..."
)

# --------------------------------------------------
# PREDICTION BUTTON
# --------------------------------------------------

if st.button("🚀 Analyze News"):

    if news.strip() == "":
        st.warning("Please enter some news text.")

    else:

        cleaned_news = clean_text(news)

        vectorized_news = tfidf.transform([cleaned_news])

        st.markdown("## 📊 Model Predictions")

        col1, col2, col3 = st.columns(3)

        # --------------------------------------------------
        # LOGISTIC REGRESSION
        # --------------------------------------------------

        with col1:

            lr_prediction = lr_model.predict(vectorized_news)[0]
            lr_probability = lr_model.predict_proba(vectorized_news)

            if lr_prediction == 1:

                st.markdown(
                    f'''
                    <div class="result-card real-card">
                    ✅ Logistic Regression<br><br>
                    REAL NEWS<br><br>
                    Confidence:<br>
                    {lr_probability[0][1] * 100:.2f}%
                    </div>
                    ''',
                    unsafe_allow_html=True
                )

            else:

                st.markdown(
                    f'''
                    <div class="result-card fake-card">
                    ❌ Logistic Regression<br><br>
                    FAKE NEWS<br><br>
                    Confidence:<br>
                    {lr_probability[0][0] * 100:.2f}%
                    </div>
                    ''',
                    unsafe_allow_html=True
                )

        # --------------------------------------------------
        # NAIVE BAYES
        # --------------------------------------------------

        with col2:

            nb_prediction = nb_model.predict(vectorized_news)[0]
            nb_probability = nb_model.predict_proba(vectorized_news)

            if nb_prediction == 1:

                st.markdown(
                    f'''
                    <div class="result-card real-card">
                    ✅ Naive Bayes<br><br>
                    REAL NEWS<br><br>
                    Confidence:<br>
                    {nb_probability[0][1] * 100:.2f}%
                    </div>
                    ''',
                    unsafe_allow_html=True
                )

            else:

                st.markdown(
                    f'''
                    <div class="result-card fake-card">
                    ❌ Naive Bayes<br><br>
                    FAKE NEWS<br><br>
                    Confidence:<br>
                    {nb_probability[0][0] * 100:.2f}%
                    </div>
                    ''',
                    unsafe_allow_html=True
                )

        # --------------------------------------------------
        # RANDOM FOREST
        # --------------------------------------------------

        with col3:

            rf_prediction = rf_model.predict(vectorized_news)[0]
            rf_probability = rf_model.predict_proba(vectorized_news)

            if rf_prediction == 1:

                st.markdown(
                    f'''
                    <div class="result-card real-card">
                    ✅ Random Forest<br><br>
                    REAL NEWS<br><br>
                    Confidence:<br>
                    {rf_probability[0][1] * 100:.2f}%
                    </div>
                    ''',
                    unsafe_allow_html=True
                )

            else:

                st.markdown(
                    f'''
                    <div class="result-card fake-card">
                    ❌ Random Forest<br><br>
                    FAKE NEWS<br><br>
                    Confidence:<br>
                    {rf_probability[0][0] * 100:.2f}%
                    </div>
                    ''',
                    unsafe_allow_html=True
                )