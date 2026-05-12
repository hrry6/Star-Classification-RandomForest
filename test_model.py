import pytest
import joblib
import pandas as pd
import numpy as np

@pytest.fixture
def model():
    return joblib.load("star_model.pkl")

@pytest.fixture
def sample_star():
    """Membuat satu baris data dummy dalam format DataFrame"""
    return pd.DataFrame([{
        'Temperature (K)': 3068,
        'Luminosity (L/Lo)': 0.0024,
        'Radius (R/Ro)': 0.17,
        'Absolute magnitude (Mv)': 16.12,
        'Star category': 0, 
        'Star color': 'Red',
        'Spectral Class': 'M'
    }])

# Check model loaded
def test_model_loaded(model):
    assert model is not None

# Check prediction shape
def test_prediction_shape(model, sample_star):
    prediction = model.predict(sample_star)
    assert len(prediction) == 1

# Known prediction (Red Dwarf - Class 0)
def test_known_prediction(model, sample_star):
    prediction = model.predict(sample_star)
    # Berdasarkan data sample_star (suhu rendah, warna merah), harusnya class 0
    assert prediction[0] == 0

# Probabilities sum to 1
def test_probability_sum(model, sample_star):
    probabilities = model.predict_proba(sample_star)
    total_prob = probabilities[0].sum()
    assert total_prob == pytest.approx(1.0, abs=1e-6)

# Parameterized Testing
@pytest.mark.parametrize(
    "temp, lum, rad, mag, color, spec, expected_class",
    [
        (3068, 0.0024, 0.17, 16.12, 'Red', 'M', 0),    # Red Dwarf
        (34000, 810000, 1324, -12.7, 'Blue', 'O', 5),  # Hyper Giant
    ]
)
def test_multiple_predictions(model, temp, lum, rad, mag, color, spec, expected_class):
    # Buat DataFrame dari parameter
    data = pd.DataFrame([{
        'Temperature (K)': temp,
        'Luminosity (L/Lo)': lum,
        'Radius (R/Ro)': rad,
        'Absolute magnitude (Mv)': mag,
        'Star category': 0, # Sesuaikan jika kolom ini ada di X Anda
        'Star color': color,
        'Spectral Class': spec
    }])
    
    prediction = model.predict(data)
    assert prediction[0] == expected_class
