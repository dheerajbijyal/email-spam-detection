"""
Central configuration for the project.

All filesystem paths are built from the project root using pathlib, so the
scripts behave the same no matter which directory they are launched from.
"""

from pathlib import Path

# Project root = the folder that contains this "src" package.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Top-level folders.
DATASETS_DIR: Path = PROJECT_ROOT / "datasets"
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"

# Default dataset file. Place your downloaded CSV here (see README.md).
DEFAULT_DATASET_PATH: Path = DATASETS_DIR / "email_dataset.csv"

# Column names the rest of the code expects after loading the dataset.
TEXT_COLUMN: str = "email_text"
LABEL_COLUMN: str = "label"

# Label values used throughout the project.
SPAM_LABEL: str = "spam"
HAM_LABEL: str = "ham"

# Train/test split settings. A fixed random state makes results reproducible.
TEST_SIZE: float = 0.2
RANDOM_STATE: int = 42

# Number of cross-validation folds used on the TRAINING set to choose the model.
CV_FOLDS: int = 5

# Smallest number of examples per class we accept before training.
MIN_EXAMPLES_PER_CLASS: int = 10

# The selected (best) complete pipeline: TF-IDF + classifier.
SELECTED_MODEL_PATH: Path = MODELS_DIR / "spam_email_model.joblib"

# Everything needed to reproduce / audit the training run (JSON).
MODEL_METADATA_PATH: Path = MODELS_DIR / "spam_email_model_metadata.json"

# Side-by-side metrics of all trained models (CSV).
MODEL_COMPARISON_PATH: Path = REPORTS_DIR / "model_comparison.csv"

# Evaluation outputs (written by src/evaluate_model.py).
CONFUSION_MATRIX_PLOT_PATH: Path = REPORTS_DIR / "confusion_matrix.png"
MODEL_COMPARISON_PLOT_PATH: Path = REPORTS_DIR / "model_comparison.png"
EVALUATION_METRICS_PATH: Path = REPORTS_DIR / "evaluation_metrics.json"


def ensure_directories() -> None:
    """Create the datasets, models and reports folders if they are missing."""
    for directory in (DATASETS_DIR, MODELS_DIR, REPORTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def to_project_relative(path: Path) -> str:
    """
    Express a path relative to the project root when it lies inside it.

    Saved files store relative paths so the project folder can be moved or
    copied to another computer without breaking them.
    """
    path = Path(path).resolve()
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def resolve_project_path(path_text: str) -> Path:
    """Turn a stored path (relative to the project root, or absolute) into a Path."""
    path = Path(path_text)
    return path if path.is_absolute() else PROJECT_ROOT / path
