"""
Interactive spam/ham classification of new emails.

Run from the project root (after training):

    python -m src.spam_classifier

You are asked for an email subject (optional) and body, and the trained model
predicts whether it is spam or a legitimate (ham) email. Type "exit" at the
subject prompt to quit.

Safety notes:
- Joblib model files can run code when they are loaded, so this program only
  loads the model produced by this project's own training script. It checks
  the file's SHA-256 fingerprint against the one training saved in
  models/spam_email_model_metadata.json and refuses to load anything else.
- Email text is only ever passed to the model as a plain string. It is never
  executed or interpreted as code.

Prediction quality:
- The model only knows the patterns in the dataset it was trained on.
  Predictions are estimates and can be wrong, especially for emails that look
  different from the training data.
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import sklearn
from sklearn.pipeline import Pipeline

from src import config
from src.data_preprocessing import combine_subject_and_body, file_sha256

EXIT_COMMANDS = {"exit", "quit"}
BODY_END_MARKER = "END"  # A line containing only this ends the email body.


def _version_hint(metadata: Dict[str, Any]) -> str:
    """Explain a load failure, naming library versions that differ from training."""
    trained = metadata.get("environment", {})
    installed = {"scikit_learn": sklearn.__version__, "joblib": joblib.__version__}
    differences = [
        f"{name} {trained[name]} at training, {version} installed now"
        for name, version in installed.items()
        if trained.get(name) and trained[name] != version
    ]
    hint = "\nRe-train in this environment with: python -m src.train_model"
    if differences:
        hint = "\nLibrary versions differ from training (" + "; ".join(differences) + ")." + hint
    return hint


def load_verified_pipeline(model_path: Path, metadata: Dict[str, Any]) -> Pipeline:
    """
    Load a saved pipeline, but only if it is the exact file training produced.

    The SHA-256 fingerprint is checked BEFORE loading, because unpickling a
    joblib file can execute code.

    Args:
        model_path: Path to the .joblib model file.
        metadata: The training metadata (must contain "model_sha256").

    Raises:
        FileNotFoundError: If the model file does not exist.
        ValueError: If the file differs from the trained model, or cannot be
            loaded as a scikit-learn Pipeline (e.g. different library versions).
    """
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"No trained model found at: {model_path}\n"
            "Train the model first with: python -m src.train_model"
        )

    expected_sha256 = metadata.get("model_sha256")
    if not expected_sha256 or file_sha256(model_path) != expected_sha256:
        raise ValueError(
            f"{model_path.name} does not match the model recorded by the training "
            "script, so it will not be loaded (model files can run code when "
            "loaded). Re-train with: python -m src.train_model"
        )

    try:
        pipeline = joblib.load(model_path)
    except Exception as error:  # unpickling can fail in many different ways
        raise ValueError(f"Could not load {model_path.name}: {error}" + _version_hint(metadata))
    if not isinstance(pipeline, Pipeline):
        raise ValueError(
            f"{model_path.name} could not be loaded as a scikit-learn Pipeline."
            + _version_hint(metadata)
        )
    return pipeline


@dataclass
class Prediction:
    """The model's answer for one email."""

    label: str  # "spam" or "ham"
    # Estimated probability for each class, or None if the model cannot provide them.
    probabilities: Optional[Dict[str, float]]
    # How many of the email's terms appear in the model's vocabulary.
    known_terms: int

    @property
    def is_spam(self) -> bool:
        return self.label == config.SPAM_LABEL


class SpamClassifier:
    """Wraps the saved TF-IDF + classifier pipeline for easy prediction."""

    def __init__(
        self,
        model_path: Path = config.SELECTED_MODEL_PATH,
        metadata_path: Path = config.MODEL_METADATA_PATH,
    ) -> None:
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)
        self.pipeline: Optional[Pipeline] = None  # Loaded by load().
        self.metadata: Dict[str, Any] = {}

    def load(self) -> None:
        """
        Load the trained pipeline after checking it was created by this project.

        Raises:
            FileNotFoundError: If the model or its metadata file is missing.
            ValueError: If the model file does not match the training metadata
                or cannot be loaded as a scikit-learn pipeline.
        """
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"No trained model found at: {self.model_path}\n"
                "Train the model first with: python -m src.train_model"
            )
        if not self.metadata_path.exists():
            raise FileNotFoundError(
                f"Model metadata not found at: {self.metadata_path}\n"
                "Without it the model cannot be verified as created by this project. "
                "Re-train with: python -m src.train_model"
            )

        try:
            with open(self.metadata_path, encoding="utf-8") as handle:
                self.metadata = json.load(handle)
        except json.JSONDecodeError as error:
            raise ValueError(f"Model metadata is not valid JSON: {self.metadata_path}\n{error}")

        self.pipeline = load_verified_pipeline(self.model_path, self.metadata)

    def _get_pipeline(self) -> Pipeline:
        """Return the loaded pipeline, loading it on first use."""
        if self.pipeline is None:
            self.load()
        return self.pipeline

    def classify(self, body: str, subject: Optional[str] = None) -> Prediction:
        """
        Classify one email given its body and optional subject.

        Raises:
            ValueError: If the body is empty.
        """
        if not body or not body.strip():
            raise ValueError("The email body is empty. Please enter some email text.")

        pipeline = self._get_pipeline()
        text = combine_subject_and_body(subject, body)

        label = str(pipeline.predict([text])[0])

        probabilities = None
        if hasattr(pipeline, "predict_proba"):  # True for both of our classifiers
            values = pipeline.predict_proba([text])[0]
            probabilities = {str(cls): float(p) for cls, p in zip(pipeline.classes_, values)}

        # Count the email's terms that the vectorizer recognises from training.
        known_terms = int(pipeline.named_steps["tfidf"].transform([text]).nnz)

        return Prediction(label, probabilities, known_terms)

    def predict(self, email_text: str) -> str:
        """Classify a single email text as "spam" or "ham"."""
        return self.classify(email_text).label

    def predict_batch(self, email_texts: List[str]) -> List[str]:
        """Classify a list of email texts. Every text must be non-empty."""
        if any(not text or not text.strip() for text in email_texts):
            raise ValueError("Every email in the batch must contain some text.")
        return [str(label) for label in self._get_pipeline().predict(list(email_texts))]


# ---------------------------------------------------------------------------
# Terminal interface
# ---------------------------------------------------------------------------

def print_model_info(metadata: Dict[str, Any]) -> None:
    """Show which model is in use and what it was trained on."""
    dataset = metadata.get("dataset", {})
    print("=" * 64)
    print("SPAM EMAIL CLASSIFIER")
    print("=" * 64)
    print(f"Model       : {metadata.get('selected_model', 'unknown')}")
    print(f"Trained at  : {metadata.get('created_at_utc', 'unknown')} (UTC)")
    print(f"Trained on  : {dataset.get('path', 'unknown')} "
          f"({dataset.get('rows_used', '?')} emails)")
    print("\nPredictions are estimates learned from the training dataset. They")
    print("can be wrong, especially for emails unlike the ones the model has seen.")
    print("=" * 64)


def read_subject() -> Optional[str]:
    """
    Ask for the subject line. Returns None if the user wants to exit.

    The subject is optional: pressing Enter gives an empty subject.
    """
    try:
        subject = input(f"\nSubject (optional, or type '{sorted(EXIT_COMMANDS)[0]}' to quit): ")
    except EOFError:  # Ctrl-D
        return None
    if subject.strip().lower() in EXIT_COMMANDS:
        return None
    return subject


def read_body() -> str:
    """
    Read a possibly multi-line email body.

    Input ends at a line containing only END (or Ctrl-D), so emails with blank
    lines between paragraphs can be typed or pasted in one go.
    """
    print(f"Body (type or paste the email; finish with a line containing only {BODY_END_MARKER}):")
    lines: List[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip() == BODY_END_MARKER:
            break
        lines.append(line)
    return "\n".join(lines)


def format_prediction(prediction: Prediction) -> str:
    """Build the result text shown after each email."""
    result = "SPAM EMAIL" if prediction.is_spam else "LEGITIMATE EMAIL"
    lines = ["-" * 64, f"Result: {result}"]

    if prediction.probabilities:
        lines.append("Model's estimated probabilities (estimates, not guarantees):")
        for label in (config.SPAM_LABEL, config.HAM_LABEL):
            if label in prediction.probabilities:
                name = "spam" if label == config.SPAM_LABEL else "legitimate (ham)"
                lines.append(f"  {name:<17} {prediction.probabilities[label]:6.1%}")
    else:
        lines.append("(This model does not provide probability estimates.)")

    if prediction.known_terms == 0:
        lines.append(
            "Note: none of the words in this email appear in the model's vocabulary,\n"
            "so the result mainly reflects how common spam and ham were in training."
        )
    lines.append("-" * 64)
    return "\n".join(lines)


def run_interactive_session(classifier: SpamClassifier) -> None:
    """Keep classifying emails until the user types exit."""
    while True:
        subject = read_subject()
        if subject is None:
            break

        body = read_body()
        try:
            prediction = classifier.classify(body, subject)
        except ValueError as error:  # empty body
            print(f"[Input rejected] {error}")
            continue
        print(format_prediction(prediction))

    print("Goodbye.")


def main() -> int:
    """Load the model and start the interactive session."""
    classifier = SpamClassifier()
    try:
        classifier.load()
    except (FileNotFoundError, ValueError) as error:
        print(f"[Error] {error}")
        return 1

    print_model_info(classifier.metadata)
    try:
        run_interactive_session(classifier)
    except KeyboardInterrupt:  # Ctrl-C
        print("\nGoodbye.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
