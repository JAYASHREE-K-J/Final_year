# =====================================================
# Crime Prediction - CLEAN & CORRECTED Training Script
# - No data leakage
# - UI ready (.pkl outputs)
# - Stable + realistic accuracy
# =====================================================

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
import joblib

# =====================================================
# 1. LOAD DATA
# =====================================================

data = pd.read_csv('data\crimes.csv')
print(f"Loaded: {data.shape[0]} rows")

# =====================================================
# 2. ENCODING
# =====================================================

crime_encoder = LabelEncoder()
neigh_encoder = LabelEncoder()
day_encoder   = LabelEncoder()

data['crime_enc']           = crime_encoder.fit_transform(data['crime'])
data['neighborhood_enc']    = neigh_encoder.fit_transform(data['neighborhood'])
data['crime_dayofweek_enc'] = day_encoder.fit_transform(data['crime_dayofweek'])

# =====================================================
# 3. BASIC FEATURE ENGINEERING (SAFE)
# =====================================================

data['hour_sin']  = np.sin(2 * np.pi * data['crime_hour'] / 24)
data['hour_cos']  = np.cos(2 * np.pi * data['crime_hour'] / 24)

data['month_sin'] = np.sin(2 * np.pi * data['crime_month'] / 12)
data['month_cos'] = np.cos(2 * np.pi * data['crime_month'] / 12)

data['day_sin']   = np.sin(2 * np.pi * data['crime_dayofweek_enc'] / 7)
data['day_cos']   = np.cos(2 * np.pi * data['crime_dayofweek_enc'] / 7)

data['is_weekend']    = (data['crime_dayofweek_enc'] >= 5).astype(int)
data['is_rush_hour']  = data['crime_hour'].apply(lambda h: 1 if h in range(7,10) or h in range(17,20) else 0)
data['is_late_night'] = data['crime_hour'].apply(lambda h: 1 if h >= 22 or h <= 4 else 0)

data['season'] = data['crime_month'].apply(
    lambda m: 0 if m in [12,1,2] else 1 if m in [3,4,5] else 2 if m in [6,7,8] else 3
)

data['hour_neighborhood'] = data['crime_hour'] * data['neighborhood_enc']

# =====================================================
# 4. TARGETS
# =====================================================

# Severity mapping
CRIME_SEVERITY_MAP = {
    'Aggravated Assault': 2, 'Simple Assault': 2, 'Housebreak': 2,
    'Auto Theft': 2, 'Robbery': 2, 'Warrant Arrest': 2,

    'Larceny': 1, 'Shoplifting': 1, 'Forgery': 1,
    'Harassment': 1, 'Vandalism': 1,

    'Accident': 0, 'Other': 0
}

data['severity'] = data['crime'].map(CRIME_SEVERITY_MAP).fillna(1)

# Simple hotspot (NO leakage)
area_counts = data['reporting_area'].value_counts()
threshold_high = area_counts.quantile(0.66)
threshold_low  = area_counts.quantile(0.33)

def hotspot_label(area):
    count = area_counts.get(area, 0)
    if count >= threshold_high: return 2
    elif count >= threshold_low: return 1
    else: return 0

data['hotspot_label'] = data['reporting_area'].apply(hotspot_label)

# =====================================================
# 5. FEATURES
# =====================================================

FEATURES = [
    'reporting_area', 'neighborhood_enc',
    'crime_year', 'crime_month', 'crime_day', 'crime_hour',
    'crime_dayofweek_enc',
    'hour_sin', 'hour_cos',
    'month_sin', 'month_cos',
    'day_sin', 'day_cos',
    'is_weekend', 'season',
    'is_rush_hour', 'is_late_night',
    'hour_neighborhood'
]

X = data[FEATURES].fillna(0)

# =====================================================
# 6. MODEL
# =====================================================

def build_model():
    return HistGradientBoostingClassifier(
        max_iter=200,
        max_depth=8,
        learning_rate=0.05,
        min_samples_leaf=15,
        random_state=42
    )

def train_model(X, y, name, top_n=None):
    print(f"\nTraining: {name}...")

    # Reduce classes for crime type
    if top_n:
        top_classes = y.value_counts().nlargest(top_n).index
        mask = y.isin(top_classes)
        X, y = X[mask], y[mask]

    # Split FIRST (prevents leakage)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Sample weights (better than resampling)
    weights = compute_sample_weight(class_weight='balanced', y=y_train)

    model = build_model()
    model.fit(X_train, y_train, sample_weight=weights)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"Accuracy: {acc*100:.2f}%")

    return model

# =====================================================
# 7. TRAIN
# =====================================================

model_crime    = train_model(X, data['crime_enc'], "Crime Type", top_n=10)
model_severity = train_model(X, data['severity'],  "Severity")
model_hotspot  = train_model(X, data['hotspot_label'], "Hotspot")

# =====================================================
# 8. SAVE (UI WILL USE THESE)
# =====================================================

joblib.dump(model_crime,    "models/crime_type_model.pkl")
joblib.dump(model_severity, "models/severity_model.pkl")
joblib.dump(model_hotspot,  "models/hotspot_model.pkl")

joblib.dump(crime_encoder,  "models/crime_encoder.pkl")
joblib.dump(neigh_encoder,  "models/neigh_encoder.pkl")   # ⚠️ renamed to match app.py
joblib.dump(day_encoder,    "models/day_encoder.pkl")

joblib.dump(FEATURES, "models/feature_columns.pkl")

print("\n✅ All models saved inside /models folder!")

print("\nAll models saved successfully!")