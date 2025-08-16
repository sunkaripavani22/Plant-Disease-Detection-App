# Plant Disease Detection App 🌿

> Deep learning-based system to detect plant diseases from leaf images and provide actionable treatment suggestions. Includes a Jupyter Notebook for training/experimentation and a Streamlit app for inference and demo.

## About

This project uses Convolutional Neural Networks (CNNs) built with TensorFlow/Keras to classify plant leaf images into disease categories and provide recommended treatments. The repository contains a training notebook, a saved model for inference, a mapping from disease labels to treatment suggestions, and a Streamlit-based web interface for easy demonstration.

## Features

* Upload a plant leaf image and get disease predictions (top-K).
* Per-class probability scores and most-likely diagnosis.
* Actionable treatment suggestions loaded from a JSON mapping.
* Lightweight Streamlit UI for quick demos.

## Files in this repository

* `Plant_Disease_Detection_App.ipynb` — Jupyter Notebook containing data exploration, model definition, training code and evaluation. (Uploaded at `/mnt/data/Plant_Disease_Detection_App.ipynb`.)
* `app.py` — Streamlit application to run inference and display results.
* `plant_disease_model.h5` *(or .tf)* — Trained model used by the Streamlit app. **(Add the actual file to repo or a release.)**
* `disease_treatments.json` — Mapping from disease labels to treatment suggestions.
* `requirements.txt` — Python package dependencies.
* `assets/` — Optional: screenshots, icons, example input images.

## Requirements

* Python 3.8+ recommended
* pip

Typical Python dependencies (also included in `requirements.txt`):

```
streamlit
tensorflow
numpy
pandas
Pillow
opencv-python
```

## Installation

1. Clone the repository:

```bash
git clone https://github.com/<your-username>/plant-disease-detection-app.git
cd plant-disease-detection-app
```

2. (Optional) Create and activate a virtual environment:

```bash
python -m venv venv
source venv/bin/activate   # macOS / Linux
venv\Scripts\activate    # Windows
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Place your trained model and mapping file in the repo root (or update `app.py` to point to their paths):

* `plant_disease_model.h5`
* `disease_treatments.json`

## Usage

### Run Streamlit app

```bash
streamlit run app.py
```

Open the URL printed by Streamlit (usually [http://localhost:8501](http://localhost:8501)) and upload a leaf image.

### Run notebook

Open `Plant_Disease_Detection_App.ipynb` in Jupyter Lab / Notebook or Google Colab to inspect training, evaluation, and data pre-processing steps.

## Model & Data

* Dataset: The model was trained on a labelled dataset of plant leaf images with multiple disease classes (update this section with the specific dataset name and source you used).
* Model: A CNN (e.g., EfficientNet / custom CNN) trained with augmentation, saved as `plant_disease_model.h5`.

**Important:** If the dataset has license restrictions, include dataset citation and license details here.

## Training & Evaluation

Key points to include (edit with exact details from your notebook):

* Data preprocessing steps (resize, normalization, augmentation)
* Train/validation split
* Model architecture and key hyperparameters
* Training procedure (optimizer, loss, epochs, batch size)
* Evaluation metrics (accuracy, precision, recall, F1-score)

Example commands (if using scripts):

```bash
python train.py --data-dir ./data --epochs 50 --batch-size 32
```

## Project structure

```
plant-disease-detection-app/
├── app.py
├── Plant_Disease_Detection_App.ipynb
├── plant_disease_model.h5
├── disease_treatments.json
├── assets/
└── README.md
```

## Troubleshooting

* **Streamlit won't start / port in use:** try `streamlit run app.py --server.port 8502`.
* **Model load error (Keras/TensorFlow):** ensure the model file is compatible with your TensorFlow version. Re-save model with `model.save('plant_disease_model.h5')` using the environment you trained in.
* **Image/Prediction mapping mismatches:** check the `class_indices` or labels order used during training and ensure `disease_treatments.json` keys match the model label names.


Tell me which of those you'd like and I will create it here.
