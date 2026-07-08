'''import pickle
import pandas as pd

# Load model
with open("models/irrigation_model.pkl", "rb") as f:
    irrigation_model = pickle.load(f)

print("MODEL EXPECTS:", irrigation_model.feature_names_in_)

# Crop mapping
crop_map = {
    "wheat": 0,
    "rice": 1,
    "cotton": 2
}

def predict_irrigation(temp, humidity, rainfall, soil, crop):
    try:
        crop_value = crop_map.get(crop.lower(), 0)

        # Correct feature order expected by the model
        data = pd.DataFrame([[
            soil,       # soil_moisture
            temp,       # temperature
            humidity,   # humidity
            rainfall,   # rainfall
            crop_value  # crop_enc
        ]], columns=[
            "soil_moisture",
            "temperature",
            "humidity",
            "rainfall",
            "crop_enc"
        ])

        print("Input for ML model:", data)
        prediction = irrigation_model.predict(data)
        return prediction[0]

    except Exception as e:
        print("ML ERROR:", e)
        return "Prediction error"
    

# Load your crop model (you can reuse irrigation dataset features if that's what you trained on)
with open("models/crop_model.pkl", "rb") as f:  # make sure you have this file
    crop_model = pickle.load(f)

with open("models/label_encoder.pkl", "rb") as f:
    crop_label_encoder = pickle.load(f)

def predict_crop(N, P, K, temperature, humidity, ph, rainfall):
    try:
        import pandas as pd

        # Build input DataFrame for model
        data = pd.DataFrame([[
            N,
            P,
            K,
            temperature,
            humidity,
            ph,
            rainfall
        ]], columns=[
            "N", "P", "K", "temperature", "humidity", "ph", "rainfall"
        ])

        prediction = crop_model.predict(data)[0]
        crop_name = crop_label_encoder.inverse_transform([prediction])[0]

        return crop_name

    except Exception as e:
        print("CROP ML ERROR:", e)
        return "Prediction error" '''

import pickle
import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
# -----------------------------
# Irrigation model
# -----------------------------
with open(os.path.join(MODELS_DIR, "irrigation_model.pkl"), "rb") as f:
    irrigation_model = pickle.load(f)

print("MODEL EXPECTS:", irrigation_model.feature_names_in_)

crop_map = {
    "wheat": 0,
    "rice": 1,
    "cotton": 2
}

def predict_irrigation(temp, humidity, rainfall, soil, crop):
    try:
        crop_value = crop_map.get(crop.lower(), 0)
        data = pd.DataFrame([[
            soil,       # soil_moisture
            temp,       # temperature
            humidity,   # humidity
            rainfall,   # rainfall
            crop_value  # crop_enc
        ]], columns=[
            "soil_moisture",
            "temperature",
            "humidity",
            "rainfall",
            "crop_enc"
        ])
        print("Input for ML model:", data)
        prediction = irrigation_model.predict(data)
        return prediction[0]
    except Exception as e:
        print("ML ERROR:", e)
        return "Prediction error"

# -----------------------------
# Crop model
# -----------------------------
# --- Crop Model ---
with open(os.path.join(MODELS_DIR, "crop_model.pkl"), "rb") as f:
    crop_model = pickle.load(f)

with open(os.path.join(MODELS_DIR, "label_encoder.pkl"), "rb") as f:
    crop_label_encoder = pickle.load(f)

def predict_crop(N, P, K, temperature, humidity, ph, rainfall):
    data = pd.DataFrame([[N, P, K, temperature, humidity, ph, rainfall]],
                        columns=["N","P","K","temperature","humidity","ph","rainfall"])
    prediction = crop_model.predict(data)[0]
    return crop_label_encoder.inverse_transform([prediction])[0]