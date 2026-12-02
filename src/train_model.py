"""
Model training.

Run from the project root:

    python -m src.train_model
    python -m src.train_model --data datasets/other.csv --no-stop-words

What this script does:
1. Load, validate and clean the dataset (src/data_preprocessing.py).
2. Check that both classes have enough examples.
3. Split into a training set and a held-out test set (stratified, seeded).
4. Build two scikit-learn Pipelines, each = TF-IDF vectorizer + classifier:
     - Multinomial Naive Bayes
     - Logistic Regression
5. Choose the model with cross-validation on the TRAINING set only.
6. Train both models on the full training set and evaluate them on the test set.
7. Save the selected pipeline, a comparison CSV and a metadata JSON file.

Why Pipelines? A Pipeline keeps the vectorizer and classifier together. When
we call pipeline.fit(X_train, y_train), the TF-IDF vocabulary is learned from
the training emails only, so no information from the test set leaks into the
model. The saved pipeline can later turn raw email text into a prediction.
"""

import argparse
import json
import platform
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from src import config
from src.data_preprocessing import (
    PreprocessingReport,
    clean_text,
    file_sha256,
    fingerprint_split,
    get_class_distribution,
    load_and_prepare_dataset,
    split_dataset,
)
from src.evaluate_model import compare_models, evaluate_pipeline

Number = Union[int, float]

NAIVE_BAYES = "multinomial_naive_bayes"
LOGISTIC_REGRESSION = "logistic_regression"

# Tokens = words of 2+ characters (scikit-learn's default rule) PLUS "!" and
# currency symbols. The default rule throws punctuation away, but "!!!" and
# "$$$" are typical of spam, so we keep them as features.
TOKEN_PATTERN = r"(?u)\b\w\w+\b|[!$£€]"

# If the smaller class makes up less than this share of the training data,
# we treat the dataset as imbalanced (see choose_class_weight()).
IMBALANCE_THRESHOLD = 0.40

# Training sets with at least this many emails use min_df=2 (see choose_min_df()).
MIN_DF_AUTO_THRESHOLD = 1000

SELECTION_CRITERION = (
    "Highest mean spam-class F1-score in stratified k-fold cross-validation on "
    "the training set. Ties are broken by higher mean spam precision (wrongly "
    "flagging a legitimate email is usually worse than missing one spam), then "
    "by preferring the simpler Naive Bayes model. The test set is NOT used for "
    "selection, so its scores remain an unbiased estimate."
)


@dataclass
class TfidfSettings:
    """Configurable TF-IDF options. All values are recorded in the metadata file."""

    # Keep only the N most frequent terms (None = no limit). Caps memory use.
    max_features: Optional[int] = 50000
    # (1, 2) = single words and pairs of words, e.g. "click" and "click here".
    ngram_range: Tuple[int, int] = (1, 2)
    # Ignore terms found in fewer than min_df emails. None = choose automatically.
    min_df: Optional[int] = None
    # Remove common English words ("the", "and", ...). Compare with
    # --no-stop-words to check whether this actually helps on your data.
    use_stop_words: bool = True
    # Use 1 + log(count) instead of the raw count, so a word repeated 50 times
    # in a long email does not dominate. Common practice for text classification.
    sublinear_tf: bool = True


# ---------------------------------------------------------------------------
# Building the pipelines
# ---------------------------------------------------------------------------

def build_vectorizer(settings: TfidfSettings, min_df: int) -> TfidfVectorizer:
    """
    Create the TF-IDF vectorizer that turns email text into numeric features.

    Text is preprocessed with clean_text(), which lowercases the text and
    replaces URLs, email addresses and numbers with placeholder tokens
    instead of deleting them, so these spam indicators are kept.
    """
    return TfidfVectorizer(
        # Note: when a custom preprocessor is given, scikit-learn skips its own
        # lowercasing step, so clean_text() does the lowercasing itself.
        preprocessor=clean_text,
        lowercase=True,
        token_pattern=TOKEN_PATTERN,
        stop_words="english" if settings.use_stop_words else None,
        ngram_range=settings.ngram_range,
        max_features=settings.max_features,
        min_df=min_df,
        sublinear_tf=settings.sublinear_tf,
    )


def build_naive_bayes_pipeline(settings: TfidfSettings, min_df: int) -> Pipeline:
    """
    TF-IDF + Multinomial Naive Bayes.

    Naive Bayes learns the class priors (how common spam is) from the
    training data, so it already accounts for class imbalance. alpha=1.0 is
    standard Laplace smoothing for words never seen in one of the classes.
    """
    return Pipeline([
        ("tfidf", build_vectorizer(settings, min_df)),
        ("classifier", MultinomialNB(alpha=1.0)),
    ])


def build_logistic_regression_pipeline(
    settings: TfidfSettings, min_df: int, class_weight: Optional[str]
) -> Pipeline:
    """
    TF-IDF + Logistic Regression.

    liblinear is a solver that works well on sparse text features.
    class_weight="balanced" (used only for imbalanced data) gives mistakes on
    the smaller class more weight, so the model does not ignore it.
    """
    return Pipeline([
        ("tfidf", build_vectorizer(settings, min_df)),
        ("classifier", LogisticRegression(
            C=1.0,
            solver="liblinear",
            max_iter=1000,
            class_weight=class_weight,
            random_state=config.RANDOM_STATE,
        )),
    ])


# ---------------------------------------------------------------------------
# Data-dependent choices (each one is printed and saved in the metadata)
# ---------------------------------------------------------------------------

def check_class_counts(df: pd.DataFrame) -> pd.DataFrame:
    """
    Make sure both spam and ham have enough examples to train and evaluate.

    Raises:
        ValueError: With instructions if a class is missing or too small.
    """
    distribution = get_class_distribution(df)
    too_small = distribution[distribution["count"] < config.MIN_EXAMPLES_PER_CLASS]
    if not too_small.empty:
        raise ValueError(
            "Not enough examples to train a classifier.\n"
            f"  Class counts after cleaning: {distribution['count'].to_dict()}\n"
            f"  Each class needs at least {config.MIN_EXAMPLES_PER_CLASS} examples "
            "(realistically, hundreds or more).\n"
            "Use a larger labelled dataset that contains both spam and ham emails. "
            "Run `python3 main.py data-info` to inspect your data."
        )
    return distribution


def choose_min_df(n_train: int, requested: Optional[int]) -> int:
    """
    Pick min_df: the minimum number of training emails a term must appear in.

    With 1,000+ training emails, terms that occur in only one email (typos,
    unique IDs) mostly add noise, so min_df=2 drops them. Smaller datasets
    keep every term (min_df=1), because dropping rare terms would remove too
    much of the vocabulary.
    """
    if requested is not None:
        return requested
    return 2 if n_train >= MIN_DF_AUTO_THRESHOLD else 1


def choose_class_weight(y_train: pd.Series) -> Optional[str]:
    """
    Decide whether Logistic Regression should use class_weight="balanced".

    It is used only when the smaller class is under IMBALANCE_THRESHOLD of the
    training data. For roughly balanced data, re-weighting is not needed.
    """
    minority_share = y_train.value_counts(normalize=True).min()
    return "balanced" if minority_share < IMBALANCE_THRESHOLD else None


# ---------------------------------------------------------------------------
# Cross-validation (model selection on the training set only)
# ---------------------------------------------------------------------------

def cross_validate_spam_metrics(
    pipeline: Pipeline, X_train: pd.Series, y_train: pd.Series, folds: int
) -> Dict[str, float]:
    """
    Estimate spam F1, precision and recall with stratified k-fold CV.

    The training set is split into `folds` parts; each part takes a turn as a
    validation set while the model (including TF-IDF) is fitted on the rest.
    The pipeline is cloned for every fold, so nothing leaks between folds.
    """
    scoring = {
        "f1": make_scorer(f1_score, pos_label=config.SPAM_LABEL, zero_division=0),
        "precision": make_scorer(precision_score, pos_label=config.SPAM_LABEL, zero_division=0),
        "recall": make_scorer(recall_score, pos_label=config.SPAM_LABEL, zero_division=0),
    }
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=config.RANDOM_STATE)
    scores = cross_validate(pipeline, X_train, y_train, cv=splitter, scoring=scoring)

    return {
        "cv_spam_f1_mean": float(np.mean(scores["test_f1"])),
        "cv_spam_f1_std": float(np.std(scores["test_f1"])),
        "cv_spam_precision_mean": float(np.mean(scores["test_precision"])),
        "cv_spam_recall_mean": float(np.mean(scores["test_recall"])),
    }


def select_best_model(results: Dict[str, Dict[str, Number]]) -> str:
    """
    Return the name of the best model according to SELECTION_CRITERION.

    Naive Bayes is listed first in `results`, and max() keeps the first of
    equal items, so an exact tie goes to the simpler model.
    """
    return max(
        results,
        key=lambda name: (
            round(results[name]["cv_spam_f1_mean"], 4),
            round(results[name]["cv_spam_precision_mean"], 4),
        ),
    )


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------

def save_model(pipeline: Pipeline, model_path: Path) -> None:
    """Save a fitted pipeline (vectorizer + classifier) with joblib."""
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)


def save_metadata(metadata: dict, metadata_path: Path) -> None:
    """Save the experiment description as human-readable JSON."""
    metadata_path = Path(metadata_path)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metadata_path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, default=str)


def _classifier_params(pipeline: Pipeline) -> dict:
    """The classifier's settings, for the metadata file."""
    return pipeline.named_steps["classifier"].get_params()


def _vectorizer_params(pipeline: Pipeline) -> dict:
    """The TF-IDF settings, with the preprocessor function stored by name."""
    params = pipeline.named_steps["tfidf"].get_params()
    preprocessor = params.get("preprocessor")
    if preprocessor is not None:
        params["preprocessor"] = f"{preprocessor.__module__}.{preprocessor.__name__}"
    params.pop("dtype", None)  # a numpy type, not useful in JSON
    return params


# ---------------------------------------------------------------------------
# Main training routine
# ---------------------------------------------------------------------------

def run_training(
    data_path: Path = config.DEFAULT_DATASET_PATH,
    settings: Optional[TfidfSettings] = None,
    cv_folds: int = config.CV_FOLDS,
    test_size: float = config.TEST_SIZE,
    random_state: int = config.RANDOM_STATE,
    model_path: Path = config.SELECTED_MODEL_PATH,
    metadata_path: Path = config.MODEL_METADATA_PATH,
    comparison_path: Path = config.MODEL_COMPARISON_PATH,
) -> Dict[str, Dict[str, Number]]:
    """
    Train, compare and save the spam classifiers.

    Returns:
        The results dict {model_name: metrics} that was written to the CSV.

    Raises:
        FileNotFoundError / ValueError: For missing data or unusable datasets.
    """
    settings = settings or TfidfSettings()
    data_path = Path(data_path)
    config.ensure_directories()

    # Step 1: load and clean the data -------------------------------------
    print("[1/6] Loading and validating the dataset...")
    df, prep_report = load_and_prepare_dataset(data_path)
    distribution = check_class_counts(df)
    print(f"      {len(df)} usable emails after cleaning "
          f"({prep_report.rows_loaded} loaded).")
    for label, row in distribution.iterrows():
        print(f"      {label:<5}: {int(row['count']):>7} ({row['percentage']:.2f}%)")

    # Step 2: split -------------------------------------------------------
    # The test set is put aside now and only used once, for the final evaluation.
    print(f"[2/6] Splitting data: {1 - test_size:.0%} train / {test_size:.0%} test "
          f"(stratified, random_state={random_state})...")
    X_train, X_test, y_train, y_test = split_dataset(df, test_size, random_state)
    print(f"      Train: {len(X_train)} emails {y_train.value_counts().to_dict()}")
    print(f"      Test : {len(X_test)} emails {y_test.value_counts().to_dict()}")

    smallest_train_class = int(y_train.value_counts().min())
    if cv_folds < 2 or cv_folds > smallest_train_class:
        raise ValueError(
            f"cv_folds must be between 2 and {smallest_train_class} (the size of the "
            f"smallest class in the training set); got {cv_folds}."
        )

    # Step 3: data-dependent settings --------------------------------------
    print("[3/6] Configuring models...")
    min_df = choose_min_df(len(X_train), settings.min_df)
    class_weight = choose_class_weight(y_train)
    print(f"      TF-IDF: ngram_range={settings.ngram_range}, "
          f"max_features={settings.max_features}, min_df={min_df}, "
          f"stop_words={'english' if settings.use_stop_words else None}")
    print(f"      Logistic Regression class_weight={class_weight} "
          f"(minority class share: {y_train.value_counts(normalize=True).min():.1%})")

    pipelines: Dict[str, Pipeline] = {
        NAIVE_BAYES: build_naive_bayes_pipeline(settings, min_df),
        LOGISTIC_REGRESSION: build_logistic_regression_pipeline(settings, min_df, class_weight),
    }

    # Step 4: cross-validation on the training set (used to choose the model) --
    print(f"[4/6] {cv_folds}-fold cross-validation on the training set...")
    results: Dict[str, Dict[str, Number]] = {}
    for name, pipeline in pipelines.items():
        results[name] = cross_validate_spam_metrics(pipeline, X_train, y_train, cv_folds)
        print(f"      {name:<24} spam F1 = {results[name]['cv_spam_f1_mean']:.4f} "
              f"(± {results[name]['cv_spam_f1_std']:.4f})")

    # Step 5: fit on the whole training set, evaluate once on the test set ----
    print("[5/6] Training on the full training set and evaluating on the test set...")
    for name, pipeline in pipelines.items():
        pipeline.fit(X_train, y_train)  # TF-IDF is fitted on training data only
        results[name].update(evaluate_pipeline(pipeline, X_test, y_test))
        print(f"      {name:<24} test accuracy = {results[name]['accuracy']:.4f}, "
              f"spam P/R/F1 = {results[name]['spam_precision']:.4f} / "
              f"{results[name]['spam_recall']:.4f} / {results[name]['spam_f1']:.4f}")

    # Step 6: select and save -------------------------------------------------
    best_name = select_best_model(results)
    for name in results:
        results[name]["selected"] = name == best_name
    best_pipeline = pipelines[best_name]
    print(f"[6/6] Selected model: {best_name} (by cross-validated spam F1)")

    save_model(best_pipeline, model_path)
    comparison = compare_models(results, comparison_path)

    metadata = build_metadata(
        data_path, prep_report, df, X_train, X_test, y_train, y_test,
        settings, min_df, class_weight, cv_folds, test_size, random_state,
        pipelines, results, best_name, model_path,
    )
    save_metadata(metadata, metadata_path)

    # Only reached if every step above succeeded.
    print("\nModel comparison (test-set metrics; CV used for selection):")
    print(comparison[["cv_spam_f1_mean", "accuracy", "spam_precision",
                      "spam_recall", "spam_f1", "selected"]].round(4).to_string())
    print("\nTraining finished. Files written:")
    print(f"  Model     : {Path(model_path).resolve()}")
    print(f"  Metadata  : {Path(metadata_path).resolve()}")
    print(f"  Comparison: {Path(comparison_path).resolve()}")
    return results


def build_metadata(
    data_path: Path,
    prep_report: PreprocessingReport,
    df: pd.DataFrame,
    X_train: pd.Series,
    X_test: pd.Series,
    y_train: pd.Series,
    y_test: pd.Series,
    settings: TfidfSettings,
    min_df: int,
    class_weight: Optional[str],
    cv_folds: int,
    test_size: float,
    random_state: int,
    pipelines: Dict[str, Pipeline],
    results: Dict[str, Dict[str, Number]],
    best_name: str,
    model_path: Path,
) -> dict:
    """Collect everything needed to reproduce and audit this training run."""
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "selected_model": best_name,
        "selection_criterion": SELECTION_CRITERION,
        "model_file": config.to_project_relative(model_path),
        # Lets evaluation detect if the model file was replaced after training.
        "model_sha256": file_sha256(Path(model_path)),
        "dataset": {
            "path": config.to_project_relative(data_path),
            "sha256": file_sha256(data_path),
            "column_mapping": asdict(prep_report.mapping),
            "combine_subject": True,  # load_and_prepare_dataset() default used above
            "rows_loaded": prep_report.rows_loaded,
            "missing_labels_removed": prep_report.missing_labels_removed,
            "empty_texts_removed": prep_report.empty_texts_removed,
            "duplicates_removed": prep_report.duplicates_removed,
            "conflicting_label_texts": prep_report.conflicting_label_texts,
            "rows_used": len(df),
            "class_counts": df[config.LABEL_COLUMN].value_counts().to_dict(),
        },
        "split": {
            "method": "sklearn.model_selection.train_test_split, stratified by label",
            "test_size": test_size,
            "random_state": random_state,
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "train_class_counts": y_train.value_counts().to_dict(),
            "test_class_counts": y_test.value_counts().to_dict(),
            # Evaluation re-creates the split and checks it matches this value.
            "test_set_sha256": fingerprint_split(X_test, y_test),
        },
        "cross_validation": {
            "method": "StratifiedKFold(shuffle=True) on the training set only",
            "folds": cv_folds,
            "random_state": config.RANDOM_STATE,
        },
        "tfidf_settings": {
            **asdict(settings),
            "min_df_used": min_df,
            "min_df_rule": f"2 if training rows >= {MIN_DF_AUTO_THRESHOLD} else 1 (unless set)",
            "vectorizer_params": _vectorizer_params(pipelines[best_name]),
            "vocabulary_size": {
                name: len(pipeline.named_steps["tfidf"].vocabulary_)
                for name, pipeline in pipelines.items()
            },
        },
        "imbalance_handling": {
            "logistic_regression_class_weight": class_weight,
            "rule": f"'balanced' if minority class share < {IMBALANCE_THRESHOLD:.0%} of training data",
            "naive_bayes": "class priors learned from training data (fit_prior=True)",
        },
        "models": {
            name: {
                "classifier": type(pipeline.named_steps["classifier"]).__name__,
                "params": _classifier_params(pipeline),
                "metrics": results[name],
            }
            for name, pipeline in pipelines.items()
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
    }


# ---------------------------------------------------------------------------
# Command-line interface: python -m src.train_model
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    """Command-line options for experimenting with the training settings."""
    defaults = TfidfSettings()
    parser = argparse.ArgumentParser(description="Train the spam email classifiers.")
    parser.add_argument("--data", default=str(config.DEFAULT_DATASET_PATH),
                        help="Path to the dataset CSV (default: datasets/email_dataset.csv)")
    parser.add_argument("--max-features", type=int, default=defaults.max_features,
                        help="Maximum TF-IDF vocabulary size; 0 = no limit (default: 50000)")
    parser.add_argument("--ngram-max", type=int, default=defaults.ngram_range[1],
                        help="Longest word sequence used as a feature (default: 2)")
    parser.add_argument("--min-df", type=int, default=None,
                        help="Minimum number of emails a term must appear in (default: automatic)")
    parser.add_argument("--no-stop-words", action="store_true",
                        help="Keep common English words instead of removing them")
    parser.add_argument("--cv-folds", type=int, default=config.CV_FOLDS,
                        help="Cross-validation folds used for model selection (default: 5)")
    parser.add_argument("--test-size", type=float, default=config.TEST_SIZE,
                        help="Fraction of data held out for testing (default: 0.2)")
    return parser


def main() -> int:
    """Parse options, run training, and report errors clearly."""
    args = build_arg_parser().parse_args()
    settings = TfidfSettings(
        max_features=args.max_features or None,
        ngram_range=(1, args.ngram_max),
        min_df=args.min_df,
        use_stop_words=not args.no_stop_words,
    )
    try:
        run_training(Path(args.data), settings, cv_folds=args.cv_folds, test_size=args.test_size)
    except (FileNotFoundError, ValueError) as error:
        print(f"\n[Error] {error}")
        print("Training did NOT complete.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
