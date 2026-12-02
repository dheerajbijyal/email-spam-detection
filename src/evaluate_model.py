"""
Model evaluation.

Run from the project root (after training):

    python -m src.evaluate_model

What this script does:
1. Read the metadata saved by training (split settings and fingerprints).
2. Load the saved model pipeline and check it is the one that was trained.
3. Reload and clean the dataset, and check it has not changed.
4. Re-create the exact training/test split and verify the test set matches.
5. Evaluate the model on the held-out test set only.
6. Save a confusion-matrix plot, a model-comparison chart and a JSON file
   with all metrics to the reports/ folder.

Note on metrics: "spam" is treated as the positive class, so
- precision = of the emails flagged as spam, how many really were spam
- recall    = of all real spam emails, how many were caught
- F1-score  = the harmonic mean of precision and recall
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import matplotlib

matplotlib.use("Agg")  # Draw to files only; no window pops up in the terminal.
import matplotlib.pyplot as plt  # noqa: E402  (must come after matplotlib.use)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline  # noqa: E402

from src import config  # noqa: E402
from src.data_preprocessing import (  # noqa: E402
    file_sha256,
    fingerprint_split,
    load_and_prepare_dataset,
    split_dataset,
)
from src.spam_classifier import load_verified_pipeline  # noqa: E402

Number = Union[int, float]

# Label order used everywhere: negative class first, positive (spam) second.
CLASS_ORDER = [config.HAM_LABEL, config.SPAM_LABEL]

# Readable names for the charts.
MODEL_DISPLAY_NAMES = {
    "multinomial_naive_bayes": "Multinomial Naive Bayes",
    "logistic_regression": "Logistic Regression",
}

# Chart colours: two clearly distinguishable series colours (blue, orange),
# a single-hue blue scale for the confusion matrix, and dark/grey text.
SERIES_COLORS = ["#2a78d6", "#eb6834"]
SEQUENTIAL_BLUES = ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#104281"]
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID_COLOR = "#e4e3df"


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, Number]:
    """
    Compute accuracy plus precision, recall and F1 for each class.

    Returns:
        A flat dict: accuracy, spam_/ham_ precision/recall/f1, macro_f1 and
        the four confusion-matrix counts (spam = positive class).
    """
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASS_ORDER, zero_division=0
    )
    # Rows = true label, columns = predicted label, in the order [ham, spam].
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=CLASS_ORDER).ravel()

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "spam_precision": float(precision[1]),
        "spam_recall": float(recall[1]),
        "spam_f1": float(f1[1]),
        "ham_precision": float(precision[0]),
        "ham_recall": float(recall[0]),
        "ham_f1": float(f1[0]),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "true_negatives": int(tn),   # ham correctly kept as ham
        "false_positives": int(fp),  # ham wrongly flagged as spam
        "false_negatives": int(fn),  # spam that slipped through as ham
        "true_positives": int(tp),   # spam correctly caught
    }


def evaluate_pipeline(
    pipeline: Pipeline, X_test: pd.Series, y_test: pd.Series
) -> Dict[str, Number]:
    """
    Evaluate a fitted pipeline on held-out test data and return its metrics.

    Used by training (for the comparison table) and by this script.
    """
    return compute_metrics(y_test, pipeline.predict(X_test))


def compare_models(
    results: Dict[str, Dict[str, Number]], output_path: Path
) -> pd.DataFrame:
    """
    Build a side-by-side metrics table for all models and save it as CSV.

    Args:
        results: {model_name: {metric_name: value}}.
        output_path: Where to write the CSV (parent folders are created).

    Returns:
        The comparison table, one row per model.
    """
    table = pd.DataFrame.from_dict(results, orient="index")
    table.index.name = "model"

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_path)
    return table


# ---------------------------------------------------------------------------
# Loading and verifying the training artefacts
# ---------------------------------------------------------------------------

def load_training_metadata(metadata_path: Path = config.MODEL_METADATA_PATH) -> Dict[str, Any]:
    """
    Read the metadata JSON written by training.

    Raises:
        FileNotFoundError: If training has not been run yet.
        ValueError: If the file is unreadable or missing required information.
    """
    metadata_path = Path(metadata_path)
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Training metadata not found: {metadata_path}\n"
            "Train the model first with: python -m src.train_model"
        )
    try:
        with open(metadata_path, encoding="utf-8") as handle:
            metadata = json.load(handle)
    except json.JSONDecodeError as error:
        raise ValueError(f"Metadata file is not valid JSON: {metadata_path}\n{error}")

    required = {
        "selected_model": None,
        "model_sha256": None,
        "dataset": ["path", "sha256", "column_mapping", "rows_used"],
        "split": ["test_size", "random_state", "test_set_sha256"],
    }
    for key, sub_keys in required.items():
        if key not in metadata or any(k not in metadata[key] for k in (sub_keys or [])):
            raise ValueError(
                f"Metadata file {metadata_path.name} is missing '{key}' information. "
                "It may come from an older version of the training script.\n"
                "Re-train with: python -m src.train_model"
            )
    return metadata


def load_model(model_path: Path, metadata: Dict[str, Any]) -> Pipeline:
    """
    Load the saved pipeline and check it is the model described by the metadata.

    Uses the same verified loader as the interactive classifier.

    Raises:
        FileNotFoundError: If the model file does not exist.
        ValueError: If the file was replaced after training or cannot be loaded.
    """
    return load_verified_pipeline(model_path, metadata)


def recreate_test_set(
    metadata: Dict[str, Any], data_path: Optional[Path] = None
) -> Tuple[pd.Series, pd.Series, Path]:
    """
    Reload the dataset and re-create the exact test set used during training.

    The same cleaning steps, column mapping, test_size and random_state are
    used. Two fingerprints from the metadata are then checked:
    the dataset file's SHA-256, and the test set's own fingerprint. If either
    differs, evaluation stops, because the results would not be valid.

    Args:
        metadata: The training metadata.
        data_path: Optional override for the dataset location (the file
            contents must still be identical).

    Returns:
        (X_test, y_test, dataset path used)
    """
    dataset_info = metadata["dataset"]
    split_info = metadata["split"]
    data_path = Path(data_path) if data_path else config.resolve_project_path(dataset_info["path"])

    if not data_path.exists():
        raise FileNotFoundError(
            f"The dataset used for training was not found at: {data_path}\n"
            "Restore the file, or pass its new location with --data."
        )
    if file_sha256(data_path) != dataset_info["sha256"]:
        raise ValueError(
            f"The dataset at {data_path} is not the same file the model was trained on "
            "(its contents have changed). The original test set cannot be re-created.\n"
            "Either restore the original file, or re-train with: python -m src.train_model"
        )

    mapping = dataset_info["column_mapping"]
    df, _ = load_and_prepare_dataset(
        data_path,
        label_column=mapping["label_column"],
        text_column=mapping["text_column"],
        combine_subject=dataset_info.get("combine_subject", True),
    )
    if len(df) != dataset_info["rows_used"]:
        raise ValueError(
            f"Cleaning produced {len(df)} rows, but training used "
            f"{dataset_info['rows_used']}. The preprocessing code may have changed "
            "since training. Re-train with: python -m src.train_model"
        )

    _, X_test, _, y_test = split_dataset(
        df, test_size=split_info["test_size"], random_state=split_info["random_state"]
    )
    if fingerprint_split(X_test, y_test) != split_info["test_set_sha256"]:
        raise ValueError(
            "The re-created test set does not match the one used during training "
            "(possibly a different pandas/scikit-learn version or changed code). "
            "Re-train with: python -m src.train_model"
        )
    return X_test, y_test, data_path


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def _style_axes(ax: plt.Axes) -> None:
    """Quiet, readable axes: no top/right border, light horizontal grid."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=10)
    ax.yaxis.grid(True, color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_confusion_matrix(
    y_true: pd.Series, y_pred: np.ndarray, output_path: Path, model_name: str
) -> Path:
    """
    Draw a labelled confusion-matrix heatmap and save it as a PNG.

    Each cell shows the number of test emails and the percentage of that
    row's true class. Colour shows the percentage, so the (much smaller) spam
    row is as easy to read as the ham row.
    """
    matrix = confusion_matrix(y_true, y_pred, labels=CLASS_ORDER)
    row_totals = matrix.sum(axis=1, keepdims=True)
    row_percent = np.divide(matrix, row_totals, out=np.zeros_like(matrix, dtype=float),
                            where=row_totals > 0) * 100

    annotations = np.array([
        [f"{count:,}\n({pct:.1f}%)" for count, pct in zip(count_row, pct_row)]
        for count_row, pct_row in zip(matrix, row_percent)
    ])

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    sns.heatmap(
        row_percent,
        annot=annotations,
        fmt="",
        cmap=LinearSegmentedColormap.from_list("blues", SEQUENTIAL_BLUES),
        vmin=0,
        vmax=100,
        linewidths=2,
        linecolor="white",
        square=True,
        cbar_kws={"label": "Share of the true class (%)"},
        annot_kws={"fontsize": 13},
        xticklabels=["Ham", "Spam"],
        yticklabels=["Ham", "Spam"],
        ax=ax,
    )
    ax.set_xlabel("Predicted label", fontsize=11, color=TEXT_PRIMARY, labelpad=8)
    ax.set_ylabel("True label", fontsize=11, color=TEXT_PRIMARY, labelpad=8)
    ax.tick_params(axis="both", labelsize=11, colors=TEXT_PRIMARY, length=0)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    ax.set_title(
        f"Confusion matrix: {MODEL_DISPLAY_NAMES.get(model_name, model_name)}\n"
        f"Held-out test set, {int(matrix.sum()):,} emails",
        fontsize=12, color=TEXT_PRIMARY, pad=12,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, facecolor="white")
    plt.close(fig)
    return output_path


def plot_model_comparison(comparison: pd.DataFrame, output_path: Path) -> Path:
    """
    Draw a grouped bar chart of test-set metrics for every trained model.

    The y-axis starts at 0 so bar heights are honest; exact values are
    printed on each bar because the differences between models can be small.
    """
    metrics = {
        "accuracy": "Accuracy",
        "spam_precision": "Spam precision",
        "spam_recall": "Spam recall",
        "spam_f1": "Spam F1-score",
    }
    missing = [m for m in metrics if m not in comparison.columns]
    if missing:
        raise ValueError(f"Model comparison file is missing columns: {missing}")

    models = list(comparison.index)
    x = np.arange(len(metrics))
    bar_width = 0.8 / len(models)

    fig, ax = plt.subplots(figsize=(8.5, 5))
    for i, model in enumerate(models):
        values = comparison.loc[model, list(metrics)].astype(float).to_numpy()
        label = MODEL_DISPLAY_NAMES.get(model, model)
        if bool(comparison.loc[model].get("selected", False)):
            label += " (selected)"
        offsets = x - 0.4 + bar_width * (i + 0.5)
        bars = ax.bar(offsets, values, width=bar_width * 0.9,
                      color=SERIES_COLORS[i % len(SERIES_COLORS)], label=label)
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in values],
                     padding=3, fontsize=9, color=TEXT_PRIMARY)

    ax.set_xticks(x)
    ax.set_xticklabels(list(metrics.values()), fontsize=10)
    ax.set_ylim(0, 1.1)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_ylabel("Score (0 to 1, higher is better)", fontsize=11, color=TEXT_PRIMARY)
    ax.set_title(
        "Model comparison on the held-out test set\n"
        "Model selected by cross-validated spam F1 on the training set",
        fontsize=12, color=TEXT_PRIMARY, pad=12,
    )
    _style_axes(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=len(models),
              frameon=False, fontsize=10)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, facecolor="white")
    plt.close(fig)
    return output_path


# ---------------------------------------------------------------------------
# Terminal output
# ---------------------------------------------------------------------------

def print_evaluation(model_name: str, metrics: Dict[str, Number], report_text: str,
                     y_test: pd.Series) -> None:
    """Print the evaluation results in a readable layout."""
    counts = y_test.value_counts()
    line = "=" * 64
    print(f"\n{line}\nEVALUATION RESULTS (held-out test set)\n{line}")
    print(f"Model      : {MODEL_DISPLAY_NAMES.get(model_name, model_name)}")
    print(f"Test emails: {len(y_test):,} "
          f"(ham {counts.get(config.HAM_LABEL, 0):,}, spam {counts.get(config.SPAM_LABEL, 0):,})")

    print("\nOverall")
    print(f"  Accuracy        {metrics['accuracy']:.4f}  share of all emails classified correctly")
    print("\nSpam class (positive class)")
    print(f"  Precision       {metrics['spam_precision']:.4f}  of emails flagged as spam, share that were spam")
    print(f"  Recall          {metrics['spam_recall']:.4f}  of all spam emails, share that were caught")
    print(f"  F1-score        {metrics['spam_f1']:.4f}  balance of precision and recall")
    print("\nHam class")
    print(f"  Precision       {metrics['ham_precision']:.4f}  of emails let through as ham, share that were ham")
    print(f"  Recall          {metrics['ham_recall']:.4f}  of all ham emails, share kept out of spam")

    print("\nConfusion matrix (rows = true label, columns = predicted label)")
    print(f"  {'':<14}{'Pred. ham':>12}{'Pred. spam':>12}")
    print(f"  {'True ham':<14}{metrics['true_negatives']:>12,}{metrics['false_positives']:>12,}")
    print(f"  {'True spam':<14}{metrics['false_negatives']:>12,}{metrics['true_positives']:>12,}")
    print(f"  -> {metrics['false_positives']:,} legitimate email(s) wrongly flagged as spam")
    print(f"  -> {metrics['false_negatives']:,} spam email(s) missed")

    print("\nClassification report")
    print(report_text)


# ---------------------------------------------------------------------------
# Main evaluation routine
# ---------------------------------------------------------------------------

def run_evaluation(
    data_path: Optional[Path] = None,
    model_path: Path = config.SELECTED_MODEL_PATH,
    metadata_path: Path = config.MODEL_METADATA_PATH,
    comparison_path: Path = config.MODEL_COMPARISON_PATH,
    confusion_matrix_path: Path = config.CONFUSION_MATRIX_PLOT_PATH,
    comparison_plot_path: Path = config.MODEL_COMPARISON_PLOT_PATH,
    metrics_path: Path = config.EVALUATION_METRICS_PATH,
) -> Dict[str, Any]:
    """
    Evaluate the saved model on the exact held-out test set from training.

    Returns:
        The evaluation results that were written to the metrics JSON file.
    """
    config.ensure_directories()

    print("[1/5] Reading training metadata...")
    metadata = load_training_metadata(metadata_path)
    model_name = metadata["selected_model"]

    print(f"[2/5] Loading model: {model_path}")
    model = load_model(model_path, metadata)

    print("[3/5] Re-creating the training/test split...")
    X_test, y_test, used_data_path = recreate_test_set(metadata, data_path)
    print(f"      Verified: dataset unchanged and test set identical to training "
          f"({len(X_test):,} emails).")

    print("[4/5] Predicting on the held-out test set...")
    y_pred = model.predict(X_test)
    metrics = compute_metrics(y_test, y_pred)
    report_text = classification_report(
        y_test, y_pred, labels=CLASS_ORDER, target_names=["ham", "spam"],
        digits=4, zero_division=0,
    )
    report_dict = classification_report(
        y_test, y_pred, labels=CLASS_ORDER, target_names=["ham", "spam"],
        output_dict=True, zero_division=0,
    )

    # Training also scored this model on this test set; the numbers must agree.
    training_metrics = metadata.get("models", {}).get(model_name, {}).get("metrics", {})
    mismatched = [
        key for key in ("accuracy", "spam_precision", "spam_recall", "spam_f1")
        if key in training_metrics and not np.isclose(training_metrics[key], metrics[key])
    ]
    if mismatched:
        print(f"      WARNING: these metrics differ from the training run: {mismatched}")

    print_evaluation(model_name, metrics, report_text, y_test)

    print("[5/5] Saving reports...")
    written = {"confusion_matrix_png": plot_confusion_matrix(
        y_test, y_pred, confusion_matrix_path, model_name)}

    comparison_path = Path(comparison_path)
    if comparison_path.exists():
        comparison = pd.read_csv(comparison_path, index_col="model")
        written["model_comparison_png"] = plot_model_comparison(comparison, comparison_plot_path)
    else:
        print(f"      WARNING: {comparison_path} not found; skipping the comparison chart. "
              "Re-run training to create it.")

    results = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "evaluated_on": "held-out test set (re-created and verified against training)",
        "model": {
            "name": model_name,
            "file": config.to_project_relative(model_path),
            "sha256": metadata["model_sha256"],
            "trained_at_utc": metadata.get("created_at_utc"),
        },
        "dataset": {
            "path": config.to_project_relative(used_data_path),
            "sha256": metadata["dataset"]["sha256"],
        },
        "test_set": {
            "rows": len(y_test),
            "class_counts": y_test.value_counts().to_dict(),
            "test_size": metadata["split"]["test_size"],
            "random_state": metadata["split"]["random_state"],
            "sha256": metadata["split"]["test_set_sha256"],
            "verified_identical_to_training": True,
        },
        "positive_class": config.SPAM_LABEL,
        "metrics": metrics,
        "confusion_matrix": {
            "labels": CLASS_ORDER,
            "rows": "true label",
            "columns": "predicted label",
            "matrix": confusion_matrix(y_test, y_pred, labels=CLASS_ORDER).tolist(),
        },
        "classification_report": report_dict,
        "matches_training_time_test_metrics": not mismatched,
        "output_files": {key: config.to_project_relative(path) for key, path in written.items()},
    }
    results["output_files"]["evaluation_metrics_json"] = config.to_project_relative(metrics_path)

    metrics_path = Path(metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    print("\nEvaluation finished. Files written:")
    for path in list(written.values()) + [metrics_path]:
        print(f"  {Path(path).resolve()}")
    return results


# ---------------------------------------------------------------------------
# Command-line interface: python -m src.evaluate_model
# ---------------------------------------------------------------------------

def main() -> int:
    """Parse options, run evaluation, and report errors clearly."""
    parser = argparse.ArgumentParser(
        description="Evaluate the trained spam model on its held-out test set."
    )
    parser.add_argument("--data", default=None,
                        help="Dataset location, if it moved since training "
                             "(the file contents must be unchanged)")
    parser.add_argument("--model", default=str(config.SELECTED_MODEL_PATH),
                        help="Path to the saved model (default: models/spam_email_model.joblib)")
    args = parser.parse_args()

    try:
        run_evaluation(data_path=Path(args.data) if args.data else None,
                       model_path=Path(args.model))
    except (FileNotFoundError, ValueError) as error:
        print(f"\n[Error] {error}")
        print("Evaluation did NOT complete.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
