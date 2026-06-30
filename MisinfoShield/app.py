import streamlit as st
import pickle
import numpy as np
import sys
import re
from nltk.corpus import stopwords
import nltk
nltk.download('stopwords', quiet=True)

st.set_page_config(page_title="MisinfoShield", page_icon="🛡️", layout="wide")

@st.cache_resource
def load_models():
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    with open('/content/drive/MyDrive/fraud_model.pkl', 'rb') as f:
        fraud_model = pickle.load(f)
    with open('/content/drive/MyDrive/fraud_scaler.pkl', 'rb') as f:
        fraud_scaler = pickle.load(f)
    with open('/content/drive/MyDrive/fakenews_model.pkl', 'rb') as f:
        news_model = pickle.load(f)
    with open('/content/drive/MyDrive/tfidf_vectorizer.pkl', 'rb') as f:
        tfidf = pickle.load(f)
    deepfake_model = load_model('/content/drive/MyDrive/deepfake_model_v2.h5', compile=False)
    return fraud_model, fraud_scaler, news_model, tfidf, deepfake_model

fraud_model, fraud_scaler, news_model, tfidf, deepfake_model = load_models()

sys.path.append('/content/drive/MyDrive/MisInfoShield')
from utils.gradcam import preprocess_image, generate_gradcam, overlay_heatmap
from utils.pdf_report import generate_report
from utils.scraper import extract_text_from_url
from PIL import Image as PILImage

def run_deepfake(model, image_input):
    # Inline pipeline — no caching issues
    img_array, original_rgb = preprocess_image(image_input)
    raw_score = float(model.predict(img_array, verbose=0)[0][0])
    # Fake=0, Real=1 — score < 0.5 means FAKE
    verdict = "FAKE" if raw_score < 0.5 else "REAL"
    confidence = (1 - raw_score) if verdict == "FAKE" else raw_score
    heatmap = generate_gradcam(model, img_array)
    overlay = overlay_heatmap(heatmap, original_rgb)
    overlay_pil = PILImage.fromarray(overlay)
    return verdict, confidence, overlay_pil, raw_score

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    stop_words = set(stopwords.words('english'))
    words = [w for w in text.split() if w not in stop_words]
    return ' '.join(words)

def news_confidence(decision_score):
    import math
    return min(1.0, 1 / (1 + math.exp(-abs(decision_score) * 0.5)))

st.title("🛡️ MisinfoShield")
st.subheader("AI Powered Defense Against Deception")
st.markdown("---")

tab1, tab2, tab3, tab4 = st.tabs([
    "🎭 Deepfake Detector",
    "📰 Fake News Detector",
    "💳 Fraud Detector",
    "🔗 URL Verifier"
])

with tab1:
    st.header("Deepfake Image Detection")
    st.write("Upload an image to check if it's AI-generated or real.")
    uploaded = st.file_uploader("Upload image", type=['jpg', 'jpeg', 'png'])

    if uploaded:
        img = PILImage.open(uploaded)
        col1, col2 = st.columns(2)
        with col1:
            st.image(img, caption="Uploaded Image", width=300)

        with st.spinner("Analyzing..."):
            verdict, confidence, overlay_pil, raw_score = run_deepfake(deepfake_model, img)

        with col2:
            st.image(overlay_pil, caption="GradCAM Heatmap", width=300)

        if verdict == "FAKE":
            st.error(f"⚠️ DEEPFAKE DETECTED — Confidence: {confidence:.2%}")
        else:
            st.success(f"✅ REAL IMAGE — Confidence: {confidence:.2%}")

        st.progress(float(confidence))

        pdf_buffer, filename = generate_report(
            module="Deepfake Detector", verdict=verdict, confidence=confidence,
            details={"Raw Score": f"{raw_score:.4f}", "File": uploaded.name}
        )
        st.download_button("📄 Download Forensics Report",
                           data=pdf_buffer.getvalue(), file_name=filename,
                           mime="application/pdf")

with tab2:
    st.header("Fake News Detection")
    st.write("Paste any news article text to verify its credibility.")
    article = st.text_area("Paste article text here", height=200)

    if st.button("Analyze Article", key="news_btn"):
        if len(article.strip()) < 50:
            st.warning("Please paste a longer article (at least 50 characters).")
        else:
            with st.spinner("Analyzing..."):
                cleaned = clean_text(article)
                vectorized = tfidf.transform([cleaned])
                prediction = news_model.predict(vectorized)[0]
                decision = news_model.decision_function(vectorized)[0]
                confidence = news_confidence(decision)
                verdict = "FAKE" if prediction == 1 else "REAL"

            if verdict == "FAKE":
                st.error(f"⚠️ FAKE NEWS DETECTED — Confidence: {confidence:.2%}")
            else:
                st.success(f"✅ CREDIBLE NEWS — Confidence: {confidence:.2%}")

            st.progress(float(confidence))

            pdf_buffer, filename = generate_report(
                module="Fake News Detector", verdict=verdict, confidence=confidence,
                details={"Article Length": f"{len(article)} chars",
                         "Word Count": str(len(article.split()))}
            )
            st.download_button("📄 Download Forensics Report",
                               data=pdf_buffer.getvalue(), file_name=filename,
                               mime="application/pdf")

with tab3:
    st.header("Financial Fraud Detection")
    st.write("Enter transaction details to check for fraud.")

    col1, col2 = st.columns(2)
    with col1:
        amount = st.number_input("Transaction Amount (₹)", min_value=0.0, value=100.0)
        time_val = st.number_input("Time (seconds from first transaction)", min_value=0.0, value=50000.0)
    with col2:
        st.info("V1–V28 are PCA-anonymized bank features. Default values (0.0) represent an average transaction.")

    with st.expander("Advanced — Enter V1 to V28 features (optional)"):
        v_cols = st.columns(4)
        v_vals = []
        for i in range(1, 29):
            with v_cols[(i-1) % 4]:
                v_vals.append(st.number_input(f"V{i}", value=0.0, format="%.4f", key=f"v{i}"))

    if st.button("Check Transaction", key="fraud_btn"):
        with st.spinner("Analyzing..."):
            amount_scaled = fraud_scaler.transform([[amount]])[0][0]
            time_scaled = fraud_scaler.transform([[time_val]])[0][0]
            features = np.array(v_vals + [amount_scaled, time_scaled]).reshape(1, -1)
            prediction = fraud_model.predict(features)[0]
            proba = fraud_model.predict_proba(features)[0]
            confidence = float(proba[prediction])
            verdict = "FRAUD" if prediction == 1 else "LEGITIMATE"

        if verdict == "FRAUD":
            st.error(f"🚨 FRAUDULENT TRANSACTION — Confidence: {confidence:.2%}")
        else:
            st.success(f"✅ LEGITIMATE TRANSACTION — Confidence: {confidence:.2%}")

        st.progress(confidence)

        pdf_buffer, filename = generate_report(
            module="Fraud Detector", verdict=verdict, confidence=confidence,
            details={"Amount": f"₹{amount}", "Fraud Probability": f"{proba[1]:.4f}"}
        )
        st.download_button("📄 Download Forensics Report",
                           data=pdf_buffer.getvalue(), file_name=filename,
                           mime="application/pdf")

with tab4:
    st.header("URL Credibility Verifier")
    st.write("Paste any public news article or webpage URL to verify its content.")
    url = st.text_input("Paste URL here", placeholder="https://example.com/article")

    if st.button("Verify URL", key="url_btn"):
        if not url.startswith("http"):
            st.warning("Please enter a valid URL starting with http:// or https://")
        else:
            with st.spinner("Fetching and analyzing..."):
                text, error = extract_text_from_url(url)

            if error:
                st.error(f"Could not fetch URL: {error}")
            else:
                st.info(f"Extracted {len(text.split())} words from the page.")
                cleaned = clean_text(text)
                vectorized = tfidf.transform([cleaned])
                prediction = news_model.predict(vectorized)[0]
                decision = news_model.decision_function(vectorized)[0]
                confidence = news_confidence(decision)
                verdict = "FAKE" if prediction == 1 else "REAL"

                if verdict == "FAKE":
                    st.error(f"⚠️ SUSPICIOUS CONTENT — Confidence: {confidence:.2%}")
                else:
                    st.success(f"✅ CONTENT APPEARS CREDIBLE — Confidence: {confidence:.2%}")

                st.progress(float(confidence))

                with st.expander("View extracted text"):
                    st.write(text[:1000] + "..." if len(text) > 1000 else text)

                pdf_buffer, filename = generate_report(
                    module="URL Verifier", verdict=verdict, confidence=confidence,
                    details={"URL": url[:80], "Words Extracted": str(len(text.split()))}
                )
                st.download_button("📄 Download Forensics Report",
                                   data=pdf_buffer.getvalue(), file_name=filename,
                                   mime="application/pdf")

st.markdown("---")
st.markdown(
    "<center>MisinfoShield · AI/ML Minor Project · InternsElite May 2026 · "
    "Suhani Mishra (241551070)</center>",
    unsafe_allow_html=True
)
