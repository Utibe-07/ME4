"""
ME4: Dolphin vs Whale Classifier
Streamlit web app - GET 324 Lab 10 Mini-Project Deliverable

Run locally with:  streamlit run app.py
"""

import json
import textwrap
import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from PIL import Image

IMG_SIZE = (224, 224)

# ============================================================
# Page config
# ============================================================
st.set_page_config(
    page_title="Cetacea ID | Dolphin vs Whale Classifier",
    page_icon="🌊",
    layout="centered",
)

# ============================================================
# Custom styling - marine research / field instrument aesthetic
# ============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700;800&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --navy: #0B2545;
    --navy-light: #13355E;
    --teal: #147D82;
    --seafoam: #A8DAD9;
    --amber: #E9862B;
    --bg: #F5F8FA;
    --ink: #1B2733;
    --muted: #5C6B7A;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    color: var(--ink);
}

.stApp {
    background: var(--bg);
}

/* Hide default Streamlit chrome for a cleaner instrument-panel look */
#MainMenu, footer {visibility: hidden;}

/* ---------- Header band ---------- */
.cetacea-header {
    background: linear-gradient(135deg, var(--navy) 0%, var(--navy-light) 100%);
    margin: -6rem -4rem 2rem -4rem;
    padding: 2.75rem 4rem 2.25rem 4rem;
    border-bottom: 3px solid var(--teal);
}
.cetacea-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    letter-spacing: 0.18em;
    color: var(--seafoam);
    text-transform: uppercase;
    margin-bottom: 0.5rem;
}
.cetacea-title {
    font-family: 'Sora', sans-serif;
    font-weight: 800;
    font-size: 2.1rem;
    color: #FFFFFF;
    margin: 0 0 0.4rem 0;
    letter-spacing: -0.01em;
}
.cetacea-subtitle {
    font-family: 'Inter', sans-serif;
    font-size: 0.95rem;
    color: #C7D6E5;
    margin: 0;
}

/* ---------- Upload zone label ---------- */
.section-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--teal);
    font-weight: 500;
    margin: 1.5rem 0 0.5rem 0;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.section-label::before {
    content: "";
    width: 18px;
    height: 2px;
    background: var(--teal);
    display: inline-block;
}

/* ---------- Specimen ID card ---------- */
.specimen-card {
    background: #FFFFFF;
    border: 1px solid #DCE4EA;
    border-radius: 10px;
    overflow: hidden;
    box-shadow: 0 2px 14px rgba(11, 37, 69, 0.07);
    margin-top: 1rem;
}
.specimen-band {
    height: 6px;
    background: linear-gradient(90deg, var(--teal), var(--navy));
}
.specimen-body {
    padding: 1.75rem 2rem;
}
.specimen-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 0.35rem;
}
.specimen-result {
    font-family: 'Sora', sans-serif;
    font-weight: 700;
    font-size: 2rem;
    color: var(--navy);
    margin: 0 0 1.1rem 0;
    display: flex;
    align-items: center;
    gap: 0.6rem;
}

/* ---------- Sonar-style confidence gauge ---------- */
.gauge-label-row {
    display: flex;
    justify-content: space-between;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: var(--muted);
    margin-bottom: 0.3rem;
}
.gauge-track {
    position: relative;
    height: 10px;
    background: #E7EDF1;
    border-radius: 6px;
    overflow: hidden;
}
.gauge-fill {
    height: 100%;
    border-radius: 6px;
    background: linear-gradient(90deg, var(--seafoam), var(--teal));
    transition: width 0.6s ease;
}
.gauge-ticks {
    display: flex;
    justify-content: space-between;
    margin-top: 0.25rem;
}
.gauge-tick {
    width: 1px;
    height: 6px;
    background: #C3CFD8;
}

/* ---------- Confidence readout number ---------- */
.confidence-readout {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.85rem;
    color: var(--navy);
    font-weight: 500;
    margin-top: 0.5rem;
}

/* ---------- Low confidence note ---------- */
.low-confidence-note {
    margin-top: 0.9rem;
    padding: 0.6rem 0.85rem;
    background: #FDF3E9;
    border-left: 3px solid var(--amber);
    border-radius: 4px;
    font-size: 0.82rem;
    color: #7A5324;
}

/* ---------- Footer ---------- */
.cetacea-footer {
    margin-top: 3rem;
    padding-top: 1.25rem;
    border-top: 1px solid #DCE4EA;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: var(--muted);
    text-align: center;
    letter-spacing: 0.03em;
}

/* Streamlit file uploader restyle */
[data-testid="stFileUploader"] {
    border: 1.5px dashed #B9C7D2;
    border-radius: 8px;
    padding: 0.5rem;
    background: #FFFFFF;
}
</style>
""", unsafe_allow_html=True)

# ============================================================
# Header
# ============================================================
st.markdown("""
<div class="cetacea-header">
    <div class="cetacea-eyebrow">Marine Species Identification &mdash; Field Tool</div>
    <div class="cetacea-title">🌊 Cetacea ID</div>
    <p class="cetacea-subtitle">CNN-based classifier distinguishing dolphins from whales, trained via MobileNetV2 transfer learning.</p>
</div>
""", unsafe_allow_html=True)


# ============================================================
# Load model (cached)
# ============================================================
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("me4_dolphin_whale_classifier.keras")
    with open("class_names.json") as f:
        class_names = json.load(f)
    return model, class_names

model, class_names = load_model()

# ============================================================
# Upload
# ============================================================
st.markdown('<div class="section-label">Upload Specimen Image</div>', unsafe_allow_html=True)
uploaded_file = st.file_uploader(
    "Choose an image", type=["jpg", "jpeg", "png"], label_visibility="collapsed"
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.markdown('<div class="section-label">Uploaded Image</div>', unsafe_allow_html=True)
    st.image(image, use_container_width=True)

    img_resized = image.resize(IMG_SIZE)
    img_array = np.array(img_resized)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    with st.spinner("Analyzing specimen..."):
        prediction = model.predict(img_array, verbose=0)[0][0]

    predicted_class = class_names[1] if prediction > 0.5 else class_names[0]
    confidence = prediction if prediction > 0.5 else 1 - prediction
    confidence_pct = confidence * 100

    icon = "🐬" if predicted_class.lower().startswith("dolphin") else "🐋"

    # ---------- Out-of-category heuristic ----------
    # This model only ever learned to choose between Dolphin and Whale - it
    # has no true concept of "neither." When the prediction sits very close
    # to 50/50, that's the model essentially saying "I can't confidently
    # place this in either bucket," which is the closest honest signal we
    # have that the image may not be a dolphin or whale at all.
    NOT_EITHER_THRESHOLD = 0.55

    # ---------- Result card ----------
    st.markdown('<div class="section-label">Classification Result</div>', unsafe_allow_html=True)

    if confidence < NOT_EITHER_THRESHOLD:
        st.markdown(textwrap.dedent(f"""\
        <div class="specimen-card">
            <div class="specimen-band" style="background: linear-gradient(90deg, #E9862B, #B85C00);"></div>
            <div class="specimen-body">
                <div class="specimen-eyebrow">Classification Result</div>
                <div class="specimen-result">❓ Not Confidently Dolphin or Whale</div>
                <div class="gauge-label-row">
                    <span>Highest confidence</span>
                    <span>{confidence_pct:.1f}%</span>
                </div>
                <div class="gauge-track">
                    <div class="gauge-fill" style="width: {confidence_pct:.1f}%; background: linear-gradient(90deg, #F3C08A, #E9862B);"></div>
                </div>
                <div class="low-confidence-note" style="margin-top: 1rem;">
                    ⚠ This image doesn't confidently match either category. It may not
                    contain a dolphin or a whale, or the animal may not be clearly
                    visible. Note: this classifier only ever chooses between "Dolphin"
                    and "Whale" &mdash; it cannot recognize other animals or objects by name,
                    so a low-confidence result like this is the closest signal it can give
                    that the image is likely something else.
                </div>
            </div>
        </div>
        """), unsafe_allow_html=True)
    else:
        low_conf_html = ""
        if confidence < 0.65:
            low_conf_html = (
                '<div class="low-confidence-note">⚠ Low-confidence reading &mdash; '
                'the model is not highly certain about this classification. '
                'Consider trying a clearer or closer image.</div>'
            )

        st.markdown(textwrap.dedent(f"""\
        <div class="specimen-card">
            <div class="specimen-band"></div>
            <div class="specimen-body">
                <div class="specimen-eyebrow">Identified Species</div>
                <div class="specimen-result">{icon} {predicted_class}</div>
                <div class="gauge-label-row">
                    <span>Confidence</span>
                    <span>{confidence_pct:.1f}%</span>
                </div>
                <div class="gauge-track">
                    <div class="gauge-fill" style="width: {confidence_pct:.1f}%;"></div>
              
                <div class="gauge-ticks">
                    <div class="gauge-tick"></div><div class="gauge-tick"></div>
                    <div class="gauge-tick"></div><div class="gauge-tick"></div>
                    <div class="gauge-tick"></div><div class="gauge-tick"></div>
                    <div class="gauge-tick"></div><div class="gauge-tick"></div>
                    <div class="gauge-tick"></div><div class="gauge-tick"></div>
                    <div class="gauge-tick"></div>
                </div>
                {low_conf_html}
            </div>
        </div>
        """), unsafe_allow_html=True)

# ============================================================
# Footer
# ============================================================
st.markdown("""
<div class="cetacea-footer">
    GET 324 &middot; AI, ML AND CONVERGENT TECHNOLOGIES &middot; LAB 10 MINI-PROJECT &middot; GROUP ME4
</div>
""", unsafe_allow_html=True)