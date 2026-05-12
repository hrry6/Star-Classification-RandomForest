# Lib
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Dataset
url = "https://github.com/YBIFoundation/Dataset/raw/main/Stars.csv"
df = pd.read_csv(url)

# Set Variable to calculate and compare 
X = df.drop('Star type', axis=1) 
y = df['Star type']

numeric_features = [
    'Temperature (K)', 
    'Luminosity (L/Lo)', 
    'Radius (R/Ro)', 
    'Absolute magnitude (Mv)'
]
categorical_features = ['Star color', 'Spectral Class']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(n_estimators=100, random_state=42))
])

# Split Data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train & Save
pipeline.fit(X_train, y_train)
joblib.dump(pipeline, "star_model.pkl")

# Validation
y_pred = pipeline.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))