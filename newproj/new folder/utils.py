"""Utility helpers for the Crime AI Intelligence Streamlit app."""

from __future__ import annotations

import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
MODELS_DIR = ROOT / 'models' if (ROOT / 'models').exists() else PROJECT_ROOT / 'models'
DATA_PATH = ROOT / 'dataset.csv'
FEATURE_COLUMNS_PATH = MODELS_DIR / 'feature_columns.pkl'
SEVERITY_MODEL_PATH = MODELS_DIR / 'severity_model.pkl'
NEIGH_ENCODER_PATH = MODELS_DIR / 'neigh_encoder.pkl'
DAY_ENCODER_PATH = MODELS_DIR / 'day_encoder.pkl'

CRIME_SEVERITY_MAP = {
    'Aggravated Assault': 2,
    'Simple Assault': 2,
    'Housebreak': 2,
    'Auto Theft': 2,
    'Robbery': 2,
    'Warrant Arrest': 2,
    'Larceny': 1,
    'Shoplifting': 1,
    'Forgery': 1,
    'Harassment': 1,
    'Vandalism': 1,
    'Accident': 0,
    'Other': 0,
}

RISK_LABELS = {0: 'Low', 1: 'Medium', 2: 'High'}
RISK_COLORS = {
    'Low': '#22c55e',
    'Medium': '#f59e0b',
    'High': '#ef4444',
}

WEEKEND_DAYS = {'Saturday', 'Sunday'}


def _load_pickle(path: Path):
    if not path.exists():
        raise FileNotFoundError(f'Missing pickle file: {path}')
    with path.open('rb') as f:
        return pickle.load(f)


def load_dataset() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f'Dataset not found: {DATA_PATH}')

    dataset = pd.read_csv(DATA_PATH)
    dataset['crime_dayofweek'] = dataset['crime_dayofweek'].astype(str).str.strip()

    for col in ['crime_year', 'crime_month', 'crime_day', 'crime_hour', 'is_night_crime']:
        if col in dataset.columns:
            dataset[col] = pd.to_numeric(dataset[col], errors='coerce').fillna(0).astype(int)

    return dataset


def _load_severity_model():
    return _load_pickle(SEVERITY_MODEL_PATH)


def _load_neighborhood_encoder():
    if NEIGH_ENCODER_PATH.exists():
        return _load_pickle(NEIGH_ENCODER_PATH)
    return None


def _load_day_encoder():
    if DAY_ENCODER_PATH.exists():
        return _load_pickle(DAY_ENCODER_PATH)
    return None


def _load_feature_columns() -> list[str]:
    if FEATURE_COLUMNS_PATH.exists():
        return list(_load_pickle(FEATURE_COLUMNS_PATH))
    return []


class FallbackRiskModel:
    def __init__(self, dataset: pd.DataFrame):
        self.dataset = dataset.copy()
        self.dataset['risk_label'] = self.dataset['crime'].map(CRIME_SEVERITY_MAP).fillna(1).astype(int).map(RISK_LABELS)
        self.feature_names = _load_feature_columns() or [
            'reporting_area', 'neighborhood_enc', 'crime_year', 'crime_month',
            'crime_day', 'crime_hour', 'crime_dayofweek_enc', 'hour_sin',
            'hour_cos', 'month_sin', 'month_cos', 'day_sin', 'day_cos',
            'is_weekend', 'season', 'is_rush_hour', 'is_late_night', 'hour_neighborhood',
        ]
        self.area_risk = self._build_probability_map('reporting_area')
        self.overall_prior = self._build_prior()

    def _build_probability_map(self, column: str) -> dict[int, np.ndarray]:
        result = {}
        for value, group in self.dataset.groupby(column):
            counts = group['risk_label'].value_counts(normalize=True)
            result[int(value)] = np.array([
                counts.get('Low', 0.0),
                counts.get('Medium', 0.0),
                counts.get('High', 0.0),
            ], dtype=float)
        return result

    def _build_prior(self) -> np.ndarray:
        counts = self.dataset['risk_label'].value_counts(normalize=True)
        return np.array([
            counts.get('Low', 0.0),
            counts.get('Medium', 0.0),
            counts.get('High', 0.0),
        ], dtype=float)

    def _get_probs(self, row: pd.Series) -> np.ndarray:
        area = int(row.get('reporting_area', -1)) if row.get('reporting_area', None) is not None else -1
        return self.area_risk.get(area, self.overall_prior)

    def predict(self, features):
        if isinstance(features, np.ndarray):
            features = pd.DataFrame(features, columns=self.feature_names)
        rows = features if isinstance(features, pd.DataFrame) else pd.DataFrame(features)
        return np.array([int(np.argmax(self._get_probs(row))) for _, row in rows.iterrows()])

    def predict_proba(self, features):
        if isinstance(features, np.ndarray):
            features = pd.DataFrame(features, columns=self.feature_names)
        rows = features if isinstance(features, pd.DataFrame) else pd.DataFrame(features)
        return np.vstack([self._get_probs(row) for _, row in rows.iterrows()])


def load_model():
    try:
        model = _load_severity_model()
        if hasattr(model, 'predict'):
            return model
    except Exception:
        pass

    dataset = load_dataset()
    return FallbackRiskModel(dataset)


def _normalize_location(location: str) -> str:
    return location.strip().lower()


def _resolve_reporting_area(location: str, dataset: pd.DataFrame) -> int:
    location_text = _normalize_location(location)
    if not location_text:
        return int(dataset['reporting_area'].mode().iloc[0])

    match = re.search(r'\b(\d{2,5})\b', location_text)
    if match:
        return int(match.group(1))

    neighborhood_candidates = dataset['neighborhood'].dropna().unique()
    for neighborhood in neighborhood_candidates:
        if neighborhood and neighborhood.lower() in location_text:
            area_code = dataset.loc[dataset['neighborhood'] == neighborhood, 'reporting_area']
            if not area_code.empty:
                return int(area_code.mode().iloc[0])

    return int(dataset['reporting_area'].mode().iloc[0])


def _encode_neighborhood(location: str, dataset: pd.DataFrame) -> int:
    encoder = _load_neighborhood_encoder()
    location_text = _normalize_location(location)
    neighborhoods = dataset['neighborhood'].dropna().astype(str).unique()

    if encoder is not None:
        candidate = None
        for neighborhood in neighborhoods:
            if neighborhood.lower() in location_text or location_text in neighborhood.lower():
                candidate = neighborhood
                break
        if candidate is None:
            candidate = dataset['neighborhood'].mode().iloc[0]
        try:
            return int(encoder.transform([candidate])[0])
        except Exception:
            pass

    mapping = {name: idx for idx, name in enumerate(neighborhoods)}
    if location_text:
        for neighborhood in neighborhoods:
            if neighborhood.lower() in location_text or location_text in neighborhood.lower():
                return mapping.get(neighborhood, 0)

    return mapping.get(dataset['neighborhood'].mode().iloc[0], 0)


def _encode_day_of_week(day_of_week: str, dataset: pd.DataFrame) -> int:
    encoder = _load_day_encoder()
    day_value = day_of_week.strip()

    if encoder is not None:
        try:
            return int(encoder.transform([day_value])[0])
        except Exception:
            pass

    unique_days = dataset['crime_dayofweek'].dropna().astype(str).unique()
    mapping = {name: idx for idx, name in enumerate(unique_days)}
    normalized = day_value.lower()
    for name in unique_days:
        if name.lower() == normalized:
            return mapping[name]

    return mapping.get(dataset['crime_dayofweek'].mode().iloc[0], 0)


def _season_from_month(month: int) -> int:
    if month in {12, 1, 2}:
        return 0
    if month in {3, 4, 5}:
        return 1
    if month in {6, 7, 8}:
        return 2
    return 3


def create_feature_vector(
    location: str,
    hour: int,
    day_of_week: str,
    month: int,
    day: int,
    dataset: pd.DataFrame,
) -> pd.DataFrame:
    default_year = int(dataset['crime_year'].mode().iloc[0]) if 'crime_year' in dataset.columns else pd.Timestamp.now().year
    reporting_area = _resolve_reporting_area(location, dataset)
    neighborhood_enc = _encode_neighborhood(location, dataset)
    dayofweek_enc = _encode_day_of_week(day_of_week, dataset)

    hour = int(hour) if hour is not None else 0
    month = int(month) if month is not None else 1
    day = int(day) if day is not None else 1

    hour_sin = np.sin(2 * np.pi * hour / 24)
    hour_cos = np.cos(2 * np.pi * hour / 24)
    month_sin = np.sin(2 * np.pi * month / 12)
    month_cos = np.cos(2 * np.pi * month / 12)
    day_sin = np.sin(2 * np.pi * dayofweek_enc / 7)
    day_cos = np.cos(2 * np.pi * dayofweek_enc / 7)
    is_weekend = int(day_of_week in WEEKEND_DAYS)
    season = _season_from_month(month)
    is_rush_hour = int(hour in list(range(7, 10)) or hour in list(range(17, 20)))
    is_late_night = int(hour >= 22 or hour <= 4)
    hour_neighborhood = int(hour * neighborhood_enc)

    values = {
        'reporting_area': reporting_area,
        'neighborhood_enc': neighborhood_enc,
        'crime_year': default_year,
        'crime_month': month,
        'crime_day': day,
        'crime_hour': hour,
        'crime_dayofweek_enc': dayofweek_enc,
        'hour_sin': hour_sin,
        'hour_cos': hour_cos,
        'month_sin': month_sin,
        'month_cos': month_cos,
        'day_sin': day_sin,
        'day_cos': day_cos,
        'is_weekend': is_weekend,
        'season': season,
        'is_rush_hour': is_rush_hour,
        'is_late_night': is_late_night,
        'hour_neighborhood': hour_neighborhood,
    }

    feature_names = _load_feature_columns()
    if feature_names:
        values = {k: values[k] for k in feature_names if k in values}

    return pd.DataFrame([values])


def map_prediction_label(predicted_value: int) -> str:
    return RISK_LABELS.get(int(predicted_value), 'Medium')


def map_prediction_color(predicted_label: str) -> str:
    return RISK_COLORS.get(predicted_label, '#60a5fa')


def enrich_dataset_with_risk(dataset: pd.DataFrame) -> pd.DataFrame:
    enriched = dataset.copy()
    enriched['risk_level'] = enriched['crime'].map(CRIME_SEVERITY_MAP).fillna(1).astype(int).map(RISK_LABELS)
    return enriched


def get_crime_type_options(dataset: pd.DataFrame) -> list[str]:
    return sorted(dataset['crime'].dropna().unique().tolist())


def get_top_risk_neighborhoods(dataset: pd.DataFrame, n: int = 5) -> dict[str, int]:
    enriched = enrich_dataset_with_risk(dataset)
    counts = (
        enriched[enriched['risk_level'] == 'High']
        ['neighborhood']
        .value_counts()
        .nlargest(n)
    )
    return counts.to_dict()


def get_location_risk_summary(location: str, dataset: pd.DataFrame) -> tuple[dict[str, int], int]:
    neighborhood = str(location).strip()
    if not neighborhood:
        return {'Low': 0, 'Medium': 0, 'High': 0}, 0

    mask = dataset['neighborhood'].astype(str).str.lower() == neighborhood.lower()
    if mask.sum() == 0:
        mask = dataset['neighborhood'].astype(str).str.contains(neighborhood.lower(), case=False, na=False)

    rows = dataset[mask]
    if rows.empty:
        rows = dataset

    risk_levels = rows['crime'].map(CRIME_SEVERITY_MAP).fillna(1).astype(int).map(RISK_LABELS)
    total = len(rows)
    if total == 0:
        return {'Low': 0, 'Medium': 0, 'High': 0}, 0

    counts = risk_levels.value_counts()
    return {
        'Low': int(round(counts.get('Low', 0) / total * 100)),
        'Medium': int(round(counts.get('Medium', 0) / total * 100)),
        'High': int(round(counts.get('High', 0) / total * 100)),
    }, total


def get_location_options(dataset: pd.DataFrame) -> list[str]:
    locations = dataset['neighborhood'].dropna().astype(str).unique().tolist()
    return sorted(locations)


def get_default_temporal(dataset: pd.DataFrame) -> tuple[str, int, int, int]:
    default_day_name = dataset['crime_dayofweek'].mode().iloc[0] if 'crime_dayofweek' in dataset.columns else 'Monday'
    default_month = int(dataset['crime_month'].mode().iloc[0]) if 'crime_month' in dataset.columns else 1
    default_day = int(dataset['crime_day'].mode().iloc[0]) if 'crime_day' in dataset.columns else 1
    default_hour = int(dataset['crime_hour'].mode().iloc[0]) if 'crime_hour' in dataset.columns else 12
    return default_day_name, default_month, default_day, default_hour
