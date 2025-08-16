import os
import json
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf

st.set_page_config(page_title="Plant Disease Classifier")

IMG_SIZE = 224
TOP_K = 3

# Sidebar: upload model and labels
model_file = st.sidebar.file_uploader("Upload model (.h5)", type=["h5"])
labels_file = st.sidebar.file_uploader("Upload labels (.json)", type=["json"])

# Function to load model from uploaded file
def load_model_from_uploaded_file(uploaded_file):
    if uploaded_file is None:
        return None
    temp_model_path = "temp_model.h5"
    with open(temp_model_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    model = tf.keras.models.load_model(temp_model_path)
    return model

# Function to load labels
def load_labels(uploaded_file):
    if uploaded_file is None:
        return None
    j = json.load(uploaded_file)
    if isinstance(j, dict):
        try:
            return [j[str(i)] for i in range(len(j))]
        except:
            return [v for k, v in sorted(j.items(), key=lambda x: int(x[0]) if str(x[0]).isdigit() else x[0])]
    return j

# Preprocess image
def preprocess(img, size=IMG_SIZE):
    if img.mode != "RGB":
        img = img.convert("RGB")
    img = img.resize((size, size))
    arr = np.asarray(img).astype("float32") / 255.0
    return np.expand_dims(arr, 0)

# Prediction
def predict(model, arr, k=TOP_K):
    p = model.predict(arr)[0]
    if p.sum() <= 0 or p.max() > 1 or not np.isclose(p.sum(), 1):
        p = tf.nn.softmax(p).numpy()
    idx = np.argsort(p)[::-1][:k]
    return [(int(i), float(p[i])) for i in idx]

# Suggested treatments dictionary
TREATMENTS = {
    "Apple_scab": "Remove all infected leaves and fruits from the tree. Prune affected branches to improve air circulation. Apply a recommended fungicide at early stages of the season and repeat as instructed on the label.",
    "Apple_Black_rot": "Prune and remove all affected areas including leaves, branches, and fruits. Dispose of infected material away from the orchard. Apply appropriate fungicide following the instructions on the product label.",
    "Corn_Common_rust": "Apply a suitable fungicide to the corn crop at the first sign of rust. Ensure good crop rotation practices to prevent recurrence. Avoid planting corn in the same location consecutively.",
    "Corn___Common_rust": "Spray an effective fungicide on affected leaves. Rotate crops in subsequent seasons to reduce disease build-up. Maintain proper spacing for better airflow and sunlight penetration.",
    "Tomato_Leaf_Mold": "Ensure proper ventilation in greenhouses or open fields. Remove heavily infected leaves. Apply fungicide recommended for leaf mold. Avoid overhead watering to reduce humidity on foliage.",
    "Tomato_Bacterial_spot": "Remove and destroy infected leaves. Avoid working with wet plants to prevent spreading bacteria. Apply copper-based sprays or other recommended bactericides as instructed.",
    "Apple___Cedar_apple_rust": "Remove infected leaves and fruits promptly. Prune branches to improve air circulation. Apply fungicide early in the season, especially before wet periods, to reduce disease spread.",
    "Potato___Early_blight": "Remove and destroy severely affected leaves and plants. Rotate crops to prevent recurring infection. Apply fungicide as per label instructions at early signs of disease. Maintain good irrigation and drainage practices.",
    "Healthy": "No treatment needed. Continue regular monitoring and good agricultural practices to maintain plant health."
}


# Page title
st.title("Plant Disease Classifier & Suggested Treatment")

# Load model and labels
model = load_model_from_uploaded_file(model_file)
labels = load_labels(labels_file)

# Upload image
img_file = st.file_uploader("Upload leaf image for prediction", type=["jpg", "jpeg", "png"])

if img_file is not None:
    img = Image.open(img_file)
    st.image(img, use_container_width=True)

    if not model:
        st.error("Please upload a model file in the sidebar.")
    else:
        arr = preprocess(img)
        top_k = st.sidebar.slider("Top K predictions", 1, 5, TOP_K)
        preds = predict(model, arr, k=top_k)

        # Show predictions
        st.subheader("Predictions")
        for i, prob in preds:
            name = labels[i] if labels and 0 <= i < len(labels) else str(i)
            st.write(f"{name} — {prob*100:.2f}%")

        # Suggested treatment (first match that exists in TREATMENTS)
        suggested_action = "No suggestion available."
        for i, prob in preds:
            label = labels[i] if labels and 0 <= i < len(labels) else str(i)
            if label in TREATMENTS:
                suggested_action = TREATMENTS[label]
                break

        st.subheader("Suggested Action")
        st.write(suggested_action)




