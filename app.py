import os
import numpy as np
from PIL import Image
import streamlit as st
import tensorflow as tf
from report_generator import generate_triage_report, get_triage_level

st.set_page_config(
    page_title="Chest X-Ray Triage Assistant",
    page_icon="🫁",
    layout="wide",
)

MODEL_PATH = os.path.join("models", "pneumonia_tf_best.keras")
IMG_SIZE = (224, 224)
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]


@st.cache_resource
def load_xray_model(path: str):
    if not os.path.exists(path):
        return None
    return tf.keras.models.load_model(path)


def preprocess_image(image: Image.Image) -> np.ndarray:
    img = image.convert("RGB").resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)
    return arr


def predict_xray(
    model, image: Image.Image, threshold: float = 0.65
) -> tuple[str, float, float]:
    input_tensor = preprocess_image(image)
    preds = model.predict(input_tensor, verbose=0)

    # Support both binary sigmoid (1 output) and softmax (2 outputs)
    if preds.shape[-1] == 1:
        prob_pneumonia = float(preds[0][0])
    else:
        prob_pneumonia = float(preds[0][1])

    if prob_pneumonia >= threshold:
        return CLASS_NAMES[1], prob_pneumonia, prob_pneumonia
    else:
        return CLASS_NAMES[0], 1.0 - prob_pneumonia, prob_pneumonia


st.title("🫁 Chest X-Ray Triage Assistant")
st.caption(
    "EfficientNetB0 Classification + Local LLM (`gemma3:4b`) Educational Triage Report Generator"
)

with st.sidebar:
    st.header("Settings")
    ollama_model = st.text_input("Ollama Model", value="gemma3:4b")
    threshold = st.slider(
        "Pneumonia Classification Threshold",
        min_value=0.30,
        max_value=0.90,
        value=0.65,
        step=0.05,
        help="Increase this value to reduce False Positives on NORMAL X-rays.",
    )
    st.markdown("---")
    st.info(
        "**Disclaimer:** This application is for educational and research purposes only. "
        "It is not intended for clinical diagnosis or patient care."
    )

model = load_xray_model(MODEL_PATH)

if model is None:
    st.error(
        f"Model file not found at `{MODEL_PATH}`.\n\n"
        "Please download `pneumonia_tf_best.keras` from Google Colab and place it inside the `models/` folder."
    )
    st.stop()

uploaded_file = st.file_uploader(
    "Upload a Chest X-Ray image (JPG / JPEG / PNG)",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Uploaded X-Ray")
        st.image(image, use_container_width=True)

    with col2:
        st.subheader("AI Prediction & Triage")
        with st.spinner("Analyzing X-ray..."):
            label, confidence, prob_pneumonia = predict_xray(
                model, image, threshold=threshold
            )
            triage_level, triage_note = get_triage_level(label, confidence)

        st.metric("Predicted Class", label)
        st.metric("Confidence", f"{confidence * 100:.2f}%")
        st.metric("Triage Priority", triage_level)
        st.progress(
            min(max(prob_pneumonia, 0.0), 1.0),
            text=f"Pneumonia Probability: {prob_pneumonia * 100:.2f}% (Threshold: {threshold:.2f})",
        )
        st.write(f"**Note:** {triage_note}")

        if st.button("Generate Educational Triage Report", type="primary"):
            with st.spinner(f"Generating report with Ollama ({ollama_model})..."):
                report_md = generate_triage_report(
                    label, confidence, model_name=ollama_model
                )
            st.markdown("---")
            st.subheader("Generated Triage Report")
            st.markdown(report_md)
else:
    st.info(
        "Upload a chest X-ray image above to run classification and generate a triage report."
    )   