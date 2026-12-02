"""
Dataset loading and preprocessing.

Responsibilities of this module:
1. Read the raw CSV dataset from the datasets/ folder.
2. Detect and validate the label and email-text columns.
3. Normalise labels to exactly "spam" or "ham".
4. Remove rows with missing labels or empty email text.
5. Remove exact duplicate records.
6. Report class balance and dataset statistics.
7. Split the data into training and testing sets.

The prepared dataset always has exactly two columns:

    label       -> "spam" or "ham" (the target, never used as an input feature)
    email_text  -> the raw email content (the only input feature)

The email text is NOT cleaned here. Text cleaning (clean_text) is applied
later, inside the training pipeline, so that exactly the same transformation
is used for training and for predicting on new emails.
"""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from src import config

# ---------------------------------------------------------------------------
# Supported column names (matched case-insensitively, in priority order)
# ---------------------------------------------------------------------------

# Columns containing text labels such as "spam" / "ham".
# "spam/ham" is used by the Kaggle CSV version of the Enron-Spam dataset,
# "v1" by the Kaggle CSV version of the SMS Spam Collection.
LABEL_COLUMN_CANDIDATES: List[str] = ["label", "category", "spam/ham", "class", "v1"]

# Columns whose *name* says "is this spam?". Here 1 means spam and 0 means ham,
# so numeric values are unambiguous. (A generic "label" column holding 0/1 is
# NOT treated this way, because we cannot know which number means spam.)
BINARY_SPAM_COLUMN_CANDIDATES: List[str] = ["spam", "is_spam"]

# Columns containing the email body.
TEXT_COLUMN_CANDIDATES: List[str] = [
    "email_text", "message", "text", "email", "body", "content", "v2",
]

# Optional subject column. If present, it is prepended to the body because
# subject lines carry useful information (e.g. "URGENT: claim your prize").
SUBJECT_COLUMN_CANDIDATES: List[str] = ["subject"]

# ---------------------------------------------------------------------------
# Label normalisation: only values whose meaning is unambiguous
# ---------------------------------------------------------------------------

SPAM_LABEL_ALIASES = {"spam", "junk"}
HAM_LABEL_ALIASES = {
    "ham", "legitimate", "legit", "not spam", "not_spam", "non-spam", "nonspam",
}
# A 0/1 column may contain only 0 and 1 ("1.0"/"0.0" are the same numbers as
# written by some spreadsheet tools). Anything else is rejected.
BINARY_SPAM_VALUES = {"1", "1.0"}
BINARY_HAM_VALUES = {"0", "0.0"}


@dataclass
class ColumnMapping:
    """Which columns of the raw CSV hold the label, the text and the subject."""

    label_column: str
    text_column: str
    subject_column: Optional[str] = None
    label_is_binary: bool = False  # True when the label column is 0/1 "is spam"


@dataclass
class PreprocessingReport:
    """Counts of what happened during preprocessing, for transparency."""

    source_path: Path
    mapping: ColumnMapping
    rows_loaded: int = 0
    missing_labels_removed: int = 0
    empty_texts_removed: int = 0
    rows_before_deduplication: int = 0
    duplicates_removed: int = 0
    conflicting_label_texts: int = 0  # same text labelled both spam and ham
    rows_final: int = 0


# ---------------------------------------------------------------------------
# 1. Loading
# ---------------------------------------------------------------------------

def load_dataset(csv_path: Path = config.DEFAULT_DATASET_PATH) -> pd.DataFrame:
    """
    Load the raw email dataset from a CSV file.

    All columns are read as strings so that, for example, a message such as
    "12345" is not turned into a number. Only truly empty fields count as
    missing: by default pandas would also treat texts such as "NA", "None" or
    "null" as missing, which would silently drop real emails. Files are read
    as UTF-8 first and fall back to Latin-1, which many older public spam
    datasets use.

    Args:
        csv_path: Path to the CSV file. Defaults to datasets/email_dataset.csv.

    Returns:
        A DataFrame with the raw contents of the CSV file.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the path is not a CSV file, or the file is empty or
            cannot be parsed as CSV.
    """
    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {csv_path}\n"
            f"Place a labelled spam/ham CSV at {config.DEFAULT_DATASET_PATH} "
            "or pass a different path. See README.md for where to get one."
        )
    if csv_path.is_dir():
        raise ValueError(f"Expected a CSV file but got a folder: {csv_path}")
    if csv_path.suffix.lower() != ".csv":
        raise ValueError(
            f"Unsupported file format '{csv_path.suffix}' for {csv_path.name}. "
            "Only .csv files are supported. If your data is a folder of "
            "individual email files, use convert_labeled_folders_to_csv()."
        )

    read_options = {"dtype": str, "keep_default_na": False, "na_values": [""]}
    try:
        try:
            df = pd.read_csv(csv_path, encoding="utf-8", **read_options)
        except UnicodeDecodeError:
            print(f"Note: {csv_path.name} is not UTF-8; reading it as Latin-1.")
            df = pd.read_csv(csv_path, encoding="latin-1", **read_options)
    except pd.errors.EmptyDataError:
        raise ValueError(f"The dataset file is empty: {csv_path}")
    except pd.errors.ParserError as error:
        raise ValueError(
            f"Could not parse {csv_path.name} as CSV. Check that fields "
            f"containing commas are wrapped in double quotes.\nDetails: {error}"
        )

    if df.empty:
        raise ValueError(f"The dataset has column headers but no rows: {csv_path}")

    return df


# ---------------------------------------------------------------------------
# 2. Column validation
# ---------------------------------------------------------------------------

def _find_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    """Return the first column in df matching a candidate name (case-insensitive)."""
    lookup = {str(column).strip().lower(): column for column in df.columns}
    for candidate in candidates:
        if candidate in lookup:
            return lookup[candidate]
    return None


def validate_columns(
    df: pd.DataFrame,
    label_column: Optional[str] = None,
    text_column: Optional[str] = None,
) -> ColumnMapping:
    """
    Work out which columns hold the label and the email text, and check they exist.

    If label_column / text_column are given, they are used as-is. Otherwise the
    columns are detected from the supported names listed at the top of this
    module. The chosen columns are always printed so nothing is assumed silently.

    Args:
        df: The raw DataFrame returned by load_dataset().
        label_column: Optional explicit name of the label column.
        text_column: Optional explicit name of the email text column.

    Returns:
        A ColumnMapping describing the columns to use.

    Raises:
        ValueError: If a required column is missing or cannot be detected.
    """
    available = list(df.columns)

    # --- Label column ---
    if label_column is not None:
        if label_column not in df.columns:
            raise ValueError(
                f"Label column '{label_column}' not found. Available columns: {available}"
            )
        label_is_binary = label_column.strip().lower() in BINARY_SPAM_COLUMN_CANDIDATES
    else:
        label_column = _find_column(df, LABEL_COLUMN_CANDIDATES)
        label_is_binary = False
        if label_column is None:
            label_column = _find_column(df, BINARY_SPAM_COLUMN_CANDIDATES)
            label_is_binary = label_column is not None
        if label_column is None:
            raise ValueError(
                "Could not find a label column.\n"
                f"  Columns in your file: {available}\n"
                f"  Supported label names: {LABEL_COLUMN_CANDIDATES} "
                f"or 0/1 columns named {BINARY_SPAM_COLUMN_CANDIDATES}\n"
                "Rename the column or pass label_column=... explicitly."
            )

    # --- Text column ---
    if text_column is not None:
        if text_column not in df.columns:
            raise ValueError(
                f"Text column '{text_column}' not found. Available columns: {available}"
            )
    else:
        text_column = _find_column(df, TEXT_COLUMN_CANDIDATES)
        if text_column is None:
            raise ValueError(
                "Could not find an email text column.\n"
                f"  Columns in your file: {available}\n"
                f"  Supported text names: {TEXT_COLUMN_CANDIDATES}\n"
                "Rename the column or pass text_column=... explicitly."
            )

    if label_column == text_column:
        raise ValueError(
            f"The same column '{label_column}' was chosen as both label and text."
        )

    # Warn if several possible text columns exist, so the user can check the choice.
    other_text_columns = [
        column for column in df.columns
        if str(column).strip().lower() in TEXT_COLUMN_CANDIDATES and column != text_column
    ]
    if other_text_columns:
        print(
            f"Note: other possible text columns were found {other_text_columns}; "
            f"using '{text_column}'. Pass text_column=... to choose differently."
        )

    subject_column = _find_column(df, SUBJECT_COLUMN_CANDIDATES)
    if subject_column in (label_column, text_column):
        subject_column = None

    mapping = ColumnMapping(label_column, text_column, subject_column, label_is_binary)
    print(
        f"Using columns -> label: '{mapping.label_column}'"
        f"{' (0/1, 1 = spam)' if mapping.label_is_binary else ''}, "
        f"text: '{mapping.text_column}'"
        f"{f', subject: {mapping.subject_column!r}' if mapping.subject_column else ''}"
    )
    return mapping


def combine_subject_and_body(subject: Optional[str], body: str) -> str:
    """
    Join a subject and body into the single text the model receives.

    Produces exactly the same format as standardize_columns() does for a
    whole dataset: "<subject>\\n\\n<body>", or just the body when there is no
    subject. Training and prediction must format emails identically.
    """
    return f"{(subject or '').strip()}\n\n{body}".lstrip()


def standardize_columns(
    df: pd.DataFrame, mapping: ColumnMapping, combine_subject: bool = True
) -> pd.DataFrame:
    """
    Reduce the raw DataFrame to the two standard columns: label and email_text.

    If a subject column exists and combine_subject is True, the subject is
    placed in front of the body. Rows whose body is missing keep a missing
    value, so that they are reported and removed later.

    Args:
        df: The raw DataFrame.
        mapping: The ColumnMapping from validate_columns().
        combine_subject: Whether to prepend the subject to the body.

    Returns:
        A new DataFrame with columns [config.LABEL_COLUMN, config.TEXT_COLUMN].
    """
    body = df[mapping.text_column]
    if mapping.subject_column and combine_subject:
        subject = df[mapping.subject_column].fillna("").str.strip()
        # Same format as combine_subject_and_body(), applied to whole columns.
        # str.cat leaves the result missing wherever the body is missing.
        text = subject.str.cat(body, sep="\n\n").str.lstrip()
    else:
        text = body

    return pd.DataFrame(
        {config.LABEL_COLUMN: df[mapping.label_column], config.TEXT_COLUMN: text}
    ).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3. Label normalisation
# ---------------------------------------------------------------------------

def normalize_labels(labels: pd.Series, label_is_binary: bool = False) -> pd.Series:
    """
    Convert label values to exactly "spam" or "ham".

    Text labels: "spam"/"junk" -> spam; "ham"/"legitimate"/"not spam"/... -> ham
    (case and surrounding spaces are ignored).
    Binary labels (only for columns named "spam" or "is_spam"): 1 -> spam, 0 -> ham.

    Missing labels stay missing; they are removed by remove_missing_and_empty().

    Args:
        labels: The raw label column.
        label_is_binary: True if the column is a 0/1 "is spam" flag.

    Returns:
        A Series containing "spam", "ham" or missing values.

    Raises:
        ValueError: If any label has an unknown or ambiguous meaning.
    """
    cleaned = labels.astype("string").str.strip().str.lower()

    mapping: Dict[str, str] = {}
    if label_is_binary:
        mapping.update({value: config.SPAM_LABEL for value in BINARY_SPAM_VALUES})
        mapping.update({value: config.HAM_LABEL for value in BINARY_HAM_VALUES})
    else:
        mapping.update({value: config.SPAM_LABEL for value in SPAM_LABEL_ALIASES})
        mapping.update({value: config.HAM_LABEL for value in HAM_LABEL_ALIASES})

    normalized = cleaned.map(mapping)

    # Any non-missing value that did not map is unknown: stop and explain.
    unknown_mask = cleaned.notna() & normalized.isna()
    if unknown_mask.any():
        unknown_counts = cleaned[unknown_mask].value_counts().head(10)
        details = ", ".join(f"'{value}' ({count} rows)" for value, count in unknown_counts.items())
        message = f"Found label values with unknown meaning: {details}."
        if label_is_binary:
            message += (
                "\nThis is a 0/1 label column: it may contain only 0 (ham) and "
                "1 (spam). Fix or remove these rows in the CSV before loading."
            )
        elif set(unknown_counts.index) <= BINARY_SPAM_VALUES | BINARY_HAM_VALUES:
            message += (
                "\nThe labels look numeric (0/1), but the column name does not say "
                "which number means spam. If 1 means spam, rename the column to "
                "'spam' (or 'is_spam'); otherwise convert the labels to 'spam'/'ham'."
            )
        else:
            message += (
                f"\nSupported spam labels: {sorted(SPAM_LABEL_ALIASES)}; "
                f"ham labels: {sorted(HAM_LABEL_ALIASES)}. "
                "Convert these values in the CSV before loading."
            )
        raise ValueError(message)

    return normalized.astype(object).where(normalized.notna(), None)


# ---------------------------------------------------------------------------
# 4. Missing / empty rows
# ---------------------------------------------------------------------------

def remove_missing_and_empty(df: pd.DataFrame) -> Tuple[pd.DataFrame, int, int]:
    """
    Remove rows with a missing label or with missing/blank email text.

    A row is "empty" only if its text is missing or contains nothing but
    whitespace. Short emails are kept, because they are still real data.

    Args:
        df: DataFrame with standard label and email_text columns.

    Returns:
        (cleaned DataFrame, number of missing-label rows removed,
         number of empty-text rows removed)
    """
    missing_label = df[config.LABEL_COLUMN].isna()
    empty_text = df[config.TEXT_COLUMN].isna() | (
        df[config.TEXT_COLUMN].astype(str).str.strip() == ""
    )

    missing_label_count = int(missing_label.sum())
    # Count empty texts only among rows not already removed for a missing label.
    empty_text_count = int((empty_text & ~missing_label).sum())

    cleaned = df[~missing_label & ~empty_text].reset_index(drop=True)
    return cleaned, missing_label_count, empty_text_count


# ---------------------------------------------------------------------------
# 5. Duplicates
# ---------------------------------------------------------------------------

def remove_duplicates(df: pd.DataFrame) -> Tuple[pd.DataFrame, int, int]:
    """
    Remove exact duplicate records (same label AND identical email text).

    Duplicates are removed because the same email appearing in both the
    training and the test set would make the evaluation look better than it
    really is.

    Texts that appear with BOTH labels are not removed automatically, because
    deciding which label is correct needs a human. They are counted and
    reported so you can review them.

    Args:
        df: DataFrame with standard label and email_text columns.

    Returns:
        (deduplicated DataFrame, number of duplicates removed,
         number of distinct texts that have conflicting labels)
    """
    before = len(df)
    deduplicated = df.drop_duplicates(
        subset=[config.LABEL_COLUMN, config.TEXT_COLUMN], keep="first"
    ).reset_index(drop=True)
    duplicates_removed = before - len(deduplicated)

    labels_per_text = deduplicated.groupby(config.TEXT_COLUMN)[config.LABEL_COLUMN].nunique()
    conflicting = int((labels_per_text > 1).sum())

    return deduplicated, duplicates_removed, conflicting


# ---------------------------------------------------------------------------
# 6. Class balance
# ---------------------------------------------------------------------------

def get_class_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """
    Count the spam and ham examples.

    Knowing the class balance matters: if only 13% of emails are spam, a model
    that always answers "ham" already scores 87% accuracy. That is why
    precision, recall and F1-score are used alongside accuracy later on.

    Args:
        df: DataFrame with a normalised label column.

    Returns:
        A DataFrame indexed by label ("ham", "spam") with columns
        "count" and "percentage".
    """
    counts = (
        df[config.LABEL_COLUMN]
        .value_counts()
        .reindex([config.HAM_LABEL, config.SPAM_LABEL], fill_value=0)
    )
    total = int(counts.sum())
    percentages = (counts / total * 100).round(2) if total else counts.astype(float)
    return pd.DataFrame({"count": counts, "percentage": percentages})


# ---------------------------------------------------------------------------
# 7. Statistics
# ---------------------------------------------------------------------------

def display_dataset_statistics(
    df: pd.DataFrame, report: Optional[PreprocessingReport] = None
) -> None:
    """
    Print a readable summary of the prepared dataset.

    Shows the cleaning summary (if a report is given), the class
    distribution, and email length statistics for each class.

    Args:
        df: The prepared DataFrame.
        report: Optional PreprocessingReport from load_and_prepare_dataset().
    """
    print("\n" + "=" * 60)
    print("DATASET STATISTICS")
    print("=" * 60)

    if report is not None:
        print(f"Source file           : {report.source_path}")
        print(f"Rows loaded           : {report.rows_loaded}")
        print(f"Missing labels removed: {report.missing_labels_removed}")
        print(f"Empty emails removed  : {report.empty_texts_removed}")
        print(f"Rows before dedup     : {report.rows_before_deduplication}")
        print(f"Duplicates removed    : {report.duplicates_removed}")
        print(f"Rows after dedup      : {report.rows_final}")
        print("  (dedup policy: rows with identical label AND identical email text are")
        print("   exact duplicates; the first occurrence is kept, the rest removed)")
        if report.conflicting_label_texts:
            print(
                f"WARNING: {report.conflicting_label_texts} email text(s) appear with "
                "both labels. Consider reviewing them in the CSV."
            )

    print("\nClass distribution:")
    distribution = get_class_distribution(df)
    for label, row in distribution.iterrows():
        print(f"  {label:<5}: {int(row['count']):>7}  ({row['percentage']:.2f}%)")

    if (distribution["count"] == 0).any():
        print("WARNING: one class has no examples. A classifier needs both spam and ham.")

    print("\nEmail length per class (characters / words):")
    lengths = pd.DataFrame(
        {
            "label": df[config.LABEL_COLUMN],
            "chars": df[config.TEXT_COLUMN].str.len(),
            "words": df[config.TEXT_COLUMN].str.split().str.len(),
        }
    )
    summary = lengths.groupby("label").agg(
        chars_mean=("chars", "mean"),
        chars_median=("chars", "median"),
        words_mean=("words", "mean"),
        words_median=("words", "median"),
        words_min=("words", "min"),
        words_max=("words", "max"),
    ).round(1)
    print(summary.to_string())
    print("=" * 60 + "\n")


# ---------------------------------------------------------------------------
# Full preparation pipeline
# ---------------------------------------------------------------------------

def load_and_prepare_dataset(
    csv_path: Path = config.DEFAULT_DATASET_PATH,
    label_column: Optional[str] = None,
    text_column: Optional[str] = None,
    combine_subject: bool = True,
) -> Tuple[pd.DataFrame, PreprocessingReport]:
    """
    Run every preprocessing step: load -> validate -> standardise ->
    normalise labels -> remove missing/empty -> remove duplicates.

    Args:
        csv_path: Path to the CSV dataset.
        label_column: Optional explicit label column name.
        text_column: Optional explicit email text column name.
        combine_subject: Prepend a "subject" column to the body if present.

    Returns:
        (prepared DataFrame with columns label/email_text, PreprocessingReport)
    """
    raw_df = load_dataset(csv_path)
    mapping = validate_columns(raw_df, label_column, text_column)
    report = PreprocessingReport(source_path=Path(csv_path), mapping=mapping,
                                 rows_loaded=len(raw_df))

    df = standardize_columns(raw_df, mapping, combine_subject)
    df[config.LABEL_COLUMN] = normalize_labels(df[config.LABEL_COLUMN], mapping.label_is_binary)

    df, report.missing_labels_removed, report.empty_texts_removed = remove_missing_and_empty(df)
    report.rows_before_deduplication = len(df)
    df, report.duplicates_removed, report.conflicting_label_texts = remove_duplicates(df)
    report.rows_final = len(df)

    if df.empty:
        raise ValueError("No usable rows remain after cleaning the dataset.")

    return df, report


# ---------------------------------------------------------------------------
# Text cleaning (used later by the training pipeline)
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """
    Normalise a single email so the TF-IDF vectorizer sees consistent text.

    Steps:
    - lowercase
    - replace URLs with the token "urltoken"
    - replace email addresses with "emailtoken"
    - replace numbers with "numtoken"
    - collapse repeated whitespace

    URLs, addresses and numbers are replaced rather than deleted: the exact
    value rarely repeats, but the fact that an email contains a link or a
    phone number is a useful signal for spam detection.

    Args:
        text: The raw email text.

    Returns:
        The cleaned text.
    """
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " urltoken ", text)
    text = re.sub(r"\S+@\S+\.\S+", " emailtoken ", text)
    text = re.sub(r"\d+(?:[.,]\d+)*", " numtoken ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ---------------------------------------------------------------------------
# Train / test split
# ---------------------------------------------------------------------------

def split_dataset(
    df: pd.DataFrame,
    test_size: float = config.TEST_SIZE,
    random_state: int = config.RANDOM_STATE,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """
    Split the prepared dataset into training and testing sets.

    Only the email text is used as input (X). The label is used only as the
    target (y) and is never part of the input features.

    The split is stratified, so the spam/ham proportions are the same in the
    training and test sets.

    Returns:
        X_train, X_test, y_train, y_test
    """
    from sklearn.model_selection import train_test_split

    class_counts = df[config.LABEL_COLUMN].value_counts()
    if len(class_counts) < 2 or class_counts.min() < 2:
        raise ValueError(
            "Need at least 2 examples of both spam and ham to split the data. "
            f"Current counts: {class_counts.to_dict()}"
        )

    X = df[config.TEXT_COLUMN]
    y = df[config.LABEL_COLUMN]
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


def file_sha256(path: Path) -> str:
    """Fingerprint of a file's bytes, so you can tell if the file has changed."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint_split(X: pd.Series, y: pd.Series) -> str:
    """
    Compute a SHA-256 fingerprint of a data split (texts, labels and their order).

    Training stores the fingerprint of its test set. Evaluation recomputes it
    after re-creating the split, which proves the model is evaluated on exactly
    the same held-out emails, without storing every test email a second time.
    """
    digest = hashlib.sha256()
    for text, label in zip(X, y):
        # The separators cannot appear in a label, so records cannot run together.
        digest.update(f"{label}\x1f{text}\x1e".encode("utf-8"))
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Helper: convert a folder-based public dataset into the expected CSV
# ---------------------------------------------------------------------------

def convert_labeled_folders_to_csv(
    folder_labels: Dict[Path, str],
    output_path: Path = config.DEFAULT_DATASET_PATH,
    overwrite: bool = False,
) -> Path:
    """
    Build a label,email_text CSV from folders of individual email files.

    Some public datasets (for example Enron-Spam) are distributed as folders
    such as enron1/ham/ and enron1/spam/, one email per .txt file. This helper
    reads every file in each folder and labels it with the folder's label.

    Example (extract the raw download inside datasets/ so Git ignores it too):
        convert_labeled_folders_to_csv({
            Path("datasets/raw/enron1/ham"): "ham",
            Path("datasets/raw/enron1/spam"): "spam",
        })

    Args:
        folder_labels: Mapping from folder path to its label ("spam"/"ham" or
            an unambiguous alias such as "junk"/"legitimate").
        output_path: Where to write the CSV.
        overwrite: Must be True to replace an existing output file.

    Returns:
        The path of the written CSV.
    """
    output_path = Path(output_path)
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"{output_path} already exists. Pass overwrite=True to replace it."
        )

    records = []
    for folder, raw_label in folder_labels.items():
        folder = Path(folder)
        if not folder.is_dir():
            raise FileNotFoundError(f"Folder not found: {folder}")
        label = normalize_labels(pd.Series([raw_label])).iloc[0]
        files = sorted(p for p in folder.iterdir() if p.is_file() and not p.name.startswith("."))
        for file_path in files:
            text = file_path.read_text(encoding="utf-8", errors="replace")
            records.append({config.LABEL_COLUMN: label, config.TEXT_COLUMN: text})
        print(f"Read {len(files)} '{label}' emails from {folder}")

    if not records:
        raise ValueError("No email files were found in the given folders.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(output_path, index=False)
    print(f"Wrote {len(records)} emails to {output_path}")
    return output_path
