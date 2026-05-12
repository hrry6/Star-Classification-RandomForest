import joblib
import time
import pandas as pd

# LOAD MODEL
model = joblib.load("star_model.pkl")
print("Model loaded successfully!")

# SAMPLE INPUT
sample_data = pd.DataFrame([{
    'Temperature (K)': 34000,
    'Luminosity (L/Lo)': 810000,
    'Radius (R/Ro)': 1324,
    'Absolute magnitude (Mv)': -12.7,
    'Star category': 5, # Masukkan jika tidak di-drop saat training
    'Star color': 'Blue',
    'Spectral Class': 'O'
}])

# LATENCY MEASUREMENT 
start_time = time.perf_counter()

prediction = model.predict(sample_data)

end_time = time.perf_counter()

latency = (end_time - start_time) * 1000

# OUTPUT
star_types = {
    0: "Red Dwarf", 1: "Brown Dwarf", 2: "White Dwarf", 
    3: "Main Sequence", 4: "Super Giants", 5: "Hyper Giants"
}

print(f"\nPrediction Class: {prediction[0]}")
print(f"Star Type: {star_types.get(prediction[0])}")
print(f"Latency: {latency:.4f} ms")
