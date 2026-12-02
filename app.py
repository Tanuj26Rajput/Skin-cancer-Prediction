from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, UnidentifiedImageError


IMAGE_SIZE = (224, 224)
MODEL_PATH = Path(__file__).with_name("skin_cancer_model.keras")

st.set_page_config(page_title="Skin Image Classifier", page_icon="🔬")


@st.cache_resource
def load_classifier() -> tf.keras.Model:
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


def main() -> None:
    st.title("Skin Image Classifier")
    st.warning(
        "For educational use only. This experimental model is not a medical device "
        "and cannot diagnose or rule out skin cancer. Do not use its output to make "
        "health decisions. For concerns about a skin lesion, consult a qualified "
        "healthcare professional."
    )
    st.write("Upload a skin image to see the model's classification score.")

    if not MODEL_PATH.is_file():
        st.error("The trained model file is missing.")
        st.code(
            'python model.py --dataset-dir "path\\to\\Skin_Data"',
            language="powershell",
        )
        st.caption("The dataset folder must contain Training and Testing subfolders.")
        return

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=("jpg", "jpeg", "png"),
    )
    if uploaded_file is None:
        return

    try:
        image = Image.open(uploaded_file).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        st.error(f"Could not read the uploaded image: {exc}")
        return

    st.image(image, caption="Uploaded image", width=700)
    try:
        model = load_classifier()
        resized_image = image.resize(IMAGE_SIZE, resample=Image.Resampling.BILINEAR)
        image_batch = np.expand_dims(np.asarray(resized_image, dtype=np.float32), axis=0)
        cancer_score = float(model.predict(image_batch, verbose=0)[0][0])
    except (OSError, ValueError, tf.errors.OpError) as exc:
        st.error(f"Could not run the model on this image: {exc}")
        return

    predicted_class = "Cancer" if cancer_score >= 0.5 else "Non_Cancer"
    st.subheader(f"Model classification: {predicted_class}")
    st.metric("Model score for Cancer", f"{cancer_score:.1%}")
    st.caption(
        "This score reflects the model's output, not the likelihood of a clinical "
        "diagnosis. The model may be wrong."
    )


if __name__ == "__main__":
    main()
