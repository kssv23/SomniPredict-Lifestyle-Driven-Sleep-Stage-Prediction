# sleep_cli_classifier.py

import joblib
import numpy as np

# Load models and objects
rf_model = joblib.load('saved_models/random_forest_model.pkl')
mlp_model = joblib.load('saved_models/mlp_classifier.pkl')
scaler = joblib.load('saved_models/standard_scaler.pkl')
label_encoder = joblib.load('saved_models/label_encoder.pkl')

# Final input features used in training (EXCLUDING Gender_Male)
input_fields = [
    'Age',
    'Sleep Start Time',
    'Sleep End Time',
    'Total Sleep Hours',
    'Exercise (mins/day)',
    'Caffeine Intake (mg)',
    'Screen Time Before Bed (mins)',
    'Work Hours (hrs/day)',
    'Productivity Score',
    'Mood Score',
    'Stress Level',
    'Sleep Quality'
]

# Sample guide
sample_input_guide = {
    'Age': 'e.g., 25',
    'Sleep Start Time': 'e.g., 23.5 (for 11:30 PM)',
    'Sleep End Time': 'e.g., 7.0 (for 7:00 AM)',
    'Total Sleep Hours': 'e.g., 7.5',
    'Exercise (mins/day)': 'e.g., 30',
    'Caffeine Intake (mg)': 'e.g., 100',
    'Screen Time Before Bed (mins)': 'e.g., 60',
    'Work Hours (hrs/day)': 'e.g., 8',
    'Productivity Score': 'e.g., 6 (on scale 1–10)',
    'Mood Score': 'e.g., 7 (on scale 1–10)',
    'Stress Level': 'e.g., 3 (on scale 1–10)',
    'Sleep Quality': 'e.g., 8 (on scale 1–10)'
}

def collect_inputs():
    print("\n🔢 Enter the following values:")
    print("📘 Sample Format Guide:")
    for field in input_fields:
        print(f"  - {field}: {sample_input_guide[field]}")
    print("\n-----------------------------------")

    inputs = []
    for field in input_fields:
        while True:
            try:
                val = float(input(f"{field}: "))
                inputs.append(val)
                break
            except ValueError:
                print("❌ Invalid input. Please enter a valid number.")
    return np.array(inputs).reshape(1, -1)

def predict_sleep_type(user_input):
    # Scale the 12 numerical features
    scaled_input = scaler.transform(user_input)

    # Predict using both models
    rf_pred = rf_model.predict(scaled_input)[0]
    mlp_pred = mlp_model.predict(scaled_input)[0]

    # Decode predicted labels
    rf_label = label_encoder.inverse_transform([rf_pred])[0]
    mlp_label = label_encoder.inverse_transform([mlp_pred])[0]

    print("\n🛏️ Predicted Dominant Sleep Stage:")
    print(f"🔹 Random Forest: {rf_label}")
    print(f"🔹 MLP Classifier: {mlp_label}")

if __name__ == "__main__":
    print("\n💤 Sleep Type Classifier - Command Line Tool")
    print("============================================")
    user_input = collect_inputs()
    predict_sleep_type(user_input)
