import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image

# --- Streamlit Page Setup ---
st.set_page_config(page_title="Eye Disease Prediction", page_icon="👁️", layout="centered")
st.title("👁️ Eye Disease Prediction System")
st.markdown("Upload an **eye image** below to detect possible diseases using Deep Learning.")

# --- Load Model ---
@st.cache_resource
def load_model():
    model_path = "model/final_model_finetuned.keras"  # adjust path if needed
    model = tf.keras.models.load_model(model_path)
    return model

model = load_model()

# --- Class Names ---
class_names = ['Bulging_Eyes', 'Crossed_Eyes', 'Glaucoma', 'Uveitis', 'cataract', 'retina_disease']

# --- Confidence Threshold ---
CONFIDENCE_THRESHOLD = 0.70  # if below this → invalid

# --- Upload Image ---
uploaded_file = st.file_uploader("📤 Upload an eye image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    try:
        img = Image.open(uploaded_file).convert("RGB")
        st.image(img, caption="Uploaded Image", use_container_width=True)

        with st.spinner("🔍 Analyzing image..."):
            # Preprocess image
            img = img.resize((224, 224))
            img_array = image.img_to_array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            # Predict
            pred = model.predict(img_array)
            pred_class = np.argmax(pred[0])
            confidence = np.max(pred[0])

        st.markdown("---")

        # Invalid Image Case
        if confidence < CONFIDENCE_THRESHOLD:
            st.error("❌ Invalid or Unrecognized Image.\nPlease upload a valid eye image.")
        else:
            st.success(f"✅ Prediction: **{class_names[pred_class]}**")
            st.info(f"Confidence: **{confidence * 100:.2f}%**")

            # Confidence Chart
            conf_data = {
                "Diseases": class_names,
                "Confidence": pred[0]
            }
            st.bar_chart(conf_data)

    except Exception as e:
        st.error(f"Error processing image: {e}")
else:
    st.info("👆 Please upload an image to begin prediction.")
