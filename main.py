"""
Entry point for the Spam Email Detection project.

Interactive menu (run from anywhere; it always works from the project root):

    python main.py

The menu starts the project's existing modules, exactly as if you had typed:

    1. Train      -> python -m src.train_model
    2. Evaluate   -> python -m src.evaluate_model
    3. Classify   -> python -m src.spam_classifier

Direct commands (no menu) are also available:

    python main.py data-info
    python main.py train
    python main.py evaluate
    python main.py predict "Congratulations! You have won a free prize..."
"""

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src import config

# Menu choice -> (description, module to run). Only these fixed modules can be
# started; nothing the user types is ever passed to a shell or run as a command.
MENU_ACTIONS: Dict[str, Tuple[str, str]] = {
    "1": ("Train machine learning models", "src.train_model"),
    "2": ("Evaluate the trained model", "src.evaluate_model"),
    "3": ("Classify an email", "src.spam_classifier"),
}
EXIT_CHOICE = "4"


# ---------------------------------------------------------------------------
# Running the project's modules
# ---------------------------------------------------------------------------

def run_module(module: str, extra_args: Optional[List[str]] = None) -> int:
    """
    Run `python -m <module>` with the same Python interpreter as this program.

    - sys.executable is the interpreter running main.py, so the same virtual
      environment (and installed packages) is used.
    - cwd=PROJECT_ROOT makes relative paths behave the same from any folder.
    - The command is a list, not a string, so no shell is involved.

    Returns:
        The module's exit code (0 means success).
    """
    command = [sys.executable, "-m", module] + (extra_args or [])
    try:
        completed = subprocess.run(command, cwd=config.PROJECT_ROOT, check=False)
    except KeyboardInterrupt:
        # Ctrl-C reaches the child process too; just report and carry on.
        print("\nStopped by user (Ctrl-C).")
        return 130
    return completed.returncode


def check_prerequisites(module: str) -> Optional[str]:
    """
    Check the files a module needs before starting it.

    Returns:
        A message explaining what is missing, or None if everything is in place.
    """
    if module == "src.train_model" and not config.DEFAULT_DATASET_PATH.exists():
        return (
            f"No dataset found at {config.DEFAULT_DATASET_PATH}\n"
            "Save a labelled CSV with 'label' (spam/ham) and 'email_text' columns "
            "there, then train again. See README.md for where to get one."
        )
    if module in ("src.evaluate_model", "src.spam_classifier") and not config.SELECTED_MODEL_PATH.exists():
        return (
            f"No trained model found at {config.SELECTED_MODEL_PATH}\n"
            "Choose option 1 to train the models first."
        )
    return None


def run_menu_action(description: str, module: str) -> None:
    """Check prerequisites, run one module and report how it went."""
    problem = check_prerequisites(module)
    if problem:
        print(f"\n[Cannot start] {problem}")
        return

    print(f"\n>>> {description}  (python -m {module})\n")
    exit_code = run_module(module)
    if exit_code == 0:
        print(f"\n<<< {description}: finished.")
    else:
        print(f"\n<<< {description}: did not complete (exit code {exit_code}). "
              "See the messages above.")


# ---------------------------------------------------------------------------
# Interactive menu
# ---------------------------------------------------------------------------

def print_menu() -> None:
    """Show the menu with the current status of the dataset and model."""
    dataset_status = "found" if config.DEFAULT_DATASET_PATH.exists() else "missing"
    model_status = "found" if config.SELECTED_MODEL_PATH.exists() else "not trained yet"

    print("\n" + "=" * 52)
    print("  SPAM EMAIL DETECTION USING MACHINE LEARNING")
    print("=" * 52)
    print(f"  Dataset: {config.to_project_relative(config.DEFAULT_DATASET_PATH)} ({dataset_status})")
    print(f"  Model  : {config.to_project_relative(config.SELECTED_MODEL_PATH)} ({model_status})")
    print("-" * 52)
    for key, (description, _) in MENU_ACTIONS.items():
        print(f"  {key}. {description}")
    print(f"  {EXIT_CHOICE}. Exit")
    print("-" * 52)


def run_menu() -> int:
    """Show the menu repeatedly until the user chooses Exit."""
    config.ensure_directories()
    while True:
        print_menu()
        try:
            choice = input(f"Enter your choice (1-{EXIT_CHOICE}): ").strip()
        except (EOFError, KeyboardInterrupt):  # Ctrl-D / Ctrl-C
            print()
            choice = EXIT_CHOICE

        if choice == EXIT_CHOICE:
            print("Goodbye.")
            return 0
        if choice in MENU_ACTIONS:
            description, module = MENU_ACTIONS[choice]
            run_menu_action(description, module)
        else:
            print(f"\n'{choice}' is not a valid option. Please enter a number from 1 to {EXIT_CHOICE}.")


# ---------------------------------------------------------------------------
# Direct commands (python main.py <command>)
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    """Define the optional direct commands. With no command, the menu is shown."""
    parser = argparse.ArgumentParser(
        description="Spam Email Detection Using Machine Learning. "
                    "Run without a command to open the interactive menu."
    )
    subparsers = parser.add_subparsers(dest="command")

    info_parser = subparsers.add_parser(
        "data-info", help="Load, clean and summarise the dataset (no training)"
    )
    info_parser.add_argument(
        "--data",
        default=str(config.DEFAULT_DATASET_PATH),
        help="Path to the dataset CSV (default: datasets/email_dataset.csv)",
    )
    info_parser.add_argument("--label-column", help="Name of the label column, if not auto-detected")
    info_parser.add_argument("--text-column", help="Name of the email text column, if not auto-detected")

    train_parser = subparsers.add_parser("train", help="Train both classifiers")
    train_parser.add_argument(
        "--data",
        default=str(config.DEFAULT_DATASET_PATH),
        help="Path to the dataset CSV (default: datasets/email_dataset.csv)",
    )

    subparsers.add_parser("evaluate", help="Evaluate the trained model on its test set")

    predict_parser = subparsers.add_parser("predict", help="Classify one email text")
    predict_parser.add_argument("text", help="The email text to classify")

    return parser


def run_data_info(data_path: str, label_column: Optional[str], text_column: Optional[str]) -> None:
    """Load and clean the dataset, then print its statistics."""
    # Imported here so that the menu and `--help` start quickly.
    from src.data_preprocessing import display_dataset_statistics, load_and_prepare_dataset

    df, report = load_and_prepare_dataset(
        Path(data_path), label_column=label_column, text_column=text_column
    )
    display_dataset_statistics(df, report)


def run_predict(text: str) -> None:
    """Classify one email text given on the command line and print the result.

    For an interactive session with subject and body, use: python -m src.spam_classifier
    """
    from src.spam_classifier import SpamClassifier, format_prediction

    print(format_prediction(SpamClassifier().classify(text)))


def main() -> int:
    """Open the menu, or run a direct command if one was given."""
    args = build_arg_parser().parse_args()
    if args.command is None:
        return run_menu()

    config.ensure_directories()
    try:
        if args.command == "data-info":
            run_data_info(args.data, args.label_column, args.text_column)
        elif args.command == "train":
            return run_module("src.train_model", ["--data", args.data])
        elif args.command == "evaluate":
            return run_module("src.evaluate_model")
        elif args.command == "predict":
            run_predict(args.text)
    except (FileNotFoundError, ValueError) as error:
        print(f"[Error] {error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
