import streamlit as st
import numpy as np
import cv2
from tensorflow.keras.models import load_model

# Load trained model
model = load_model("soil_model.h5")

# Soil classes exactly as in your dataset
soil_types = ["Alluvial soil", "black soil", "clay soil", "red soil"]

# Map soil to best crops
soil_to_crops = {
    "Alluvial soil": ["Wheat", "Rice"],
    "black soil": ["Cotton", "Soybean"],
    "clay soil": ["Rice", "Maize"],
    "red soil": ["Groundnut", "Millets"]
}

st.set_page_config(page_title="Soil Classifier & Crop Recommender", layout="centered")
st.title("🌱 Soil Classification & Crop Recommendation")

# Upload image
uploaded_file = st.file_uploader("Upload a soil image", type=["jpg","png","jpeg"])

if uploaded_file is not None:
    # Read image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    
    # Preprocess for model
    img_resized = cv2.resize(img, (128,128))
    img_normalized = img_resized / 255.0
    img_input = np.expand_dims(img_normalized, axis=0)
    
    # Predict
    prediction = model.predict(img_input)[0]
    soil_index = np.argmax(prediction)
    soil = soil_types[soil_index]
    confidence = prediction[soil_index] * 100
    
    # Display results
    st.image(img, caption=f"Uploaded Soil Image", use_column_width=True)
    st.markdown(f"### Predicted Soil: **{soil}**")
    st.markdown(f"**Prediction Confidence:** {confidence:.2f}%")
    
    st.markdown("### ✅ Best Crops for this Soil:")
    for crop in soil_to_crops[soil]:
        st.write(f"- {crop}")
