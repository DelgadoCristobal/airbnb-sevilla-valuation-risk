"""Project paths, constants, landmarks, and feature definitions."""

from pathlib import Path

BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
PROCESSED_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = BASE_DIR / "models"
REPORTS_DIR: Path = BASE_DIR / "reports"
ARTIFACT_PATH: Path = MODELS_DIR / "tasador.joblib"

RANDOM_STATE: int = 42

# Business domain cap excluding ~1% extreme luxury/placeholder nightly prices
MAX_PRICE_SCOPE: float = 1000.0
HOST_COL: str = "host_id"
N_OUTER_SPLITS: int = 5
N_INNER_SPLITS: int = 3
CALIBRATION_HOST_FRACTION: float = 0.25

NOMINAL_LEVELS: tuple[float, ...] = (0.80, 0.90)
MONDRIAN_BINS: int = 10
MONDRIAN_MIN_BIN: int = 30
SEGMENT_WARNING_PP: float = 5.0
MIN_SEGMENT_ROWS_PER_FOLD: int = 10

# Demand-outcome columns excluded from production features (tested only in E2)
DEMAND_OUTCOME_COLS: list[str] = ["availability_365", "reviews_per_month"]

# Ablation feature groups
INE_FEATURES: list[str] = ["renta_media_ine"]
REVIEW_FEATURES: list[str] = [
    "log_number_of_reviews",
    "has_reviews",
    "review_scores_rating",
]
SENTIMENT_FEATURES: list[str] = ["sentiment_bayesian"]

# Key Seville landmarks (latitude, longitude) for spatial distance features
SEVILLA_LANDMARKS: dict[str, tuple[float, float]] = {
    "catedral": (37.3861, -5.9926),
    "santa_justa": (37.3917, -5.9756),
    "triana": (37.3863, -6.0022),
    "plaza_espana": (37.3772, -5.9869),
}

NUMERIC_FEATURES: list[str] = [
    "latitude",
    "longitude",
    "accommodates",
    "bedrooms",
    "bathrooms_num",
    "minimum_nights",
    "renta_media_ine",
    "dist_catedral_km",
    "dist_santa_justa_km",
    "dist_triana_km",
    "dist_plaza_espana_km",
    "log_number_of_reviews",
    "review_scores_rating",
    "sentiment_bayesian",
    "host_listings_count",
    "amenities_count",
]

BINARY_FEATURES: list[str] = [
    "host_is_superhost_bin",
    "has_reviews",
    "has_pool",
    "has_ac",
    "has_parking",
    "has_elevator",
    "has_balcony",
    "has_workspace",
]

CATEGORICAL_FEATURES: list[str] = [
    "room_type",
    "neighbourhood_group_cleansed",
]

PROPERTY_TYPE_FEATURES: list[str] = ["property_type"]

TARGET_COL: str = "price"
