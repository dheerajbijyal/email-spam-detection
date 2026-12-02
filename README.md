# Spam Email Detection Using Machine Learning

A command-line machine learning project that classifies emails as **spam**
(unwanted or suspicious) or **ham** (legitimate), using TF-IDF text features
with Multinomial Naive Bayes and Logistic Regression.

> **Note:** This repository contains the code only. **No dataset and no
> trained model are included.** You need to download a labelled dataset and
> train the model yourself (instructions below). No performance figures are
> reported here, because they depend entirely on the dataset you use.

---

## Table of contents

1. [Project overview](#project-overview)
2. [Problem statement](#problem-statement)
3. [Project objectives](#project-objectives)
4. [Features](#features)
5. [Technologies used](#technologies-used)
6. [Machine learning algorithms](#machine-learning-algorithms)
7. [Project directory structure](#project-directory-structure)
8. [Dataset description](#dataset-description)
9. [Dataset acquisition](#dataset-acquisition)
10. [Expected CSV format](#expected-csv-format)
11. [Requirements](#python-and-environment-requirements)
12. [Virtual environment setup](#virtual-environment-setup)
13. [Installing dependencies](#installing-dependencies)
14. [Training the model](#training-the-model)
15. [Evaluating the model](#evaluating-the-model)
16. [Classifying emails interactively](#classifying-emails-interactively)
17. [Using the main menu](#using-the-main-menu)
18. [How it works: concepts explained](#how-it-works-concepts-explained)
19. [Generated reports and model files](#generated-reports-and-model-files)
20. [Limitations](#limitations)
21. [Possible future improvements](#possible-future-improvements)
22. [Uploading to GitHub](#uploading-to-github)
23. [Dataset licensing and attribution](#dataset-licensing-and-attribution)

---

## Project overview

The project builds a complete, reproducible machine learning workflow for text
classification:

```
 CSV dataset ──► load & clean ──► stratified train/test split
                                        │
                ┌───────────────────────┴───────────────────────┐
                ▼                                               ▼
        training set (80%)                               test set (20%)
                │                                     (put aside, untouched)
   5-fold cross-validation picks the                            │
   better of two pipelines:                                     │
     TF-IDF + Multinomial Naive Bayes                           │
     TF-IDF + Logistic Regression                               │
                │                                               │
   both trained on the full training set ──────► evaluated once on the test set
                │                                               │
   selected pipeline saved to models/              metrics, charts saved to reports/
                │
   used by the interactive classifier for new emails
```

Everything is run from the terminal: a training script, an evaluation script,
an interactive classifier and a menu that ties them together.

## Problem statement

Spam email wastes time, clutters inboxes and is a common route for phishing
and fraud. Writing fixed rules by hand (for example, "flag every email that
contains *free*") does not work well: spammers change their wording, and many
legitimate emails use the same words.

This project instead **learns** to tell spam from legitimate email using
examples that are already labelled, and measures how well it does on emails it
has never seen.

## Project objectives

- Load, validate and clean a labelled email dataset.
- Convert email text into numerical features using TF-IDF.
- Train and compare two classifiers: Multinomial Naive Bayes and Logistic Regression.
- Choose the better model using a clearly documented, unbiased procedure.
- Evaluate the chosen model with accuracy, precision, recall, F1-score and a confusion matrix.
- Save the model and reports so results are reproducible.
- Let a user classify new emails from the terminal.

## Features

| Area | What the project does |
|------|-----------------------|
| Data loading | Reads CSV files (UTF-8, with Latin-1 fallback); detects common column names automatically |
| Data validation | Clear errors for missing files, non-CSV files, missing columns and unknown labels |
| Label normalisation | Maps `spam`/`junk` → spam and `ham`/`legitimate`/`not spam` → ham; refuses to guess ambiguous labels such as `0`/`1` in a generic `label` column |
| Data cleaning | Removes rows with missing labels or empty text, and exact duplicates; reports texts that appear with both labels |
| Dataset statistics | Class balance and email-length statistics (`python main.py data-info`) |
| Training | Two scikit-learn pipelines, stratified split, cross-validated model selection, imbalance handling |
| Evaluation | Re-creates the exact test set (verified by fingerprints), prints metrics, saves charts and JSON |
| Classification | Interactive terminal tool: optional subject + body → SPAM EMAIL / LEGITIMATE EMAIL with probability estimates |
| Main menu | `python main.py` runs training, evaluation and classification from one menu |
| Safety | Only loads the model file created by this project's own training run (SHA-256 check) |

## Technologies used

| Technology | Purpose |
|------------|---------|
| Python 3.9+ | Programming language |
| pandas | Loading and cleaning the CSV dataset |
| NumPy | Numerical operations |
| scikit-learn | TF-IDF, classifiers, pipelines, cross-validation, metrics |
| joblib | Saving and loading the trained pipeline |
| Matplotlib | Saving charts as PNG files |
| Seaborn | Confusion-matrix heatmap |

The exact version ranges are in [`requirements.txt`](requirements.txt).

## Machine learning algorithms

| Algorithm | Role | Key settings |
|-----------|------|--------------|
| **TF-IDF** (`TfidfVectorizer`) | Turns text into numbers | word and word-pair features (`ngram_range=(1, 2)`), up to 50,000 features, English stop words removed, `sublinear_tf=True` |
| **Multinomial Naive Bayes** (`MultinomialNB`) | Classifier 1 | `alpha=1.0` (Laplace smoothing) |
| **Logistic Regression** (`LogisticRegression`) | Classifier 2 | `solver="liblinear"`, `C=1.0`, `class_weight="balanced"` when the data is imbalanced |

Each classifier is combined with its own TF-IDF vectorizer in a scikit-learn
`Pipeline`. Both are explained in more detail in
[How it works](#how-it-works-concepts-explained).

## Project directory structure

```
SpamEmailDetection/
├── datasets/                  # Your dataset CSV goes here (not included)
│   └── .gitkeep
├── models/                    # Trained model + metadata (created by training)
│   └── .gitkeep
├── reports/                   # Metrics and charts (created by training/evaluation)
│   └── .gitkeep
├── src/
│   ├── __init__.py
│   ├── config.py              # All paths and settings in one place
│   ├── data_preprocessing.py  # Load, validate, clean, split the data
│   ├── train_model.py         # Train and compare models, save the best one
│   ├── evaluate_model.py      # Evaluate on the test set, save charts and metrics
│   └── spam_classifier.py     # Interactive classification of new emails
├── main.py                    # Terminal menu and direct commands
├── requirements.txt           # Python package dependencies
├── .gitignore                 # Files Git should not track
└── README.md
```

## Dataset description

The project needs a **labelled** dataset: a collection of real emails where
each one has already been marked as spam or ham by people. The model learns
from these examples.

**No dataset is included in this repository.** Datasets can be large and come
with their own licences, so you download one yourself.

Things worth knowing about any dataset you choose:

- **Class balance**: real datasets usually contain more ham than spam (or vice
  versa). The training script prints the balance and adjusts for it.
- **Age and source**: a model only learns the kind of spam present in its
  training data. Spam from 2005 looks different from spam today.
- **Emails vs. SMS**: some popular "spam" datasets contain SMS text messages,
  not emails. They work with this code but the project would then be detecting
  SMS spam; say so in any report.

## Dataset acquisition

The project does **not** download datasets automatically. Some well-known
public options:

| Dataset | Content | How to use it here |
|---------|---------|--------------------|
| **Enron-Spam** (Metsis, Androutsopoulos & Paliouras, 2006) | Real emails; ham from Enron employees, spam from several sources | Original form: folders of `.txt` files → convert (see below). A CSV version with `Subject`, `Message`, `Spam/Ham` columns is also shared on Kaggle and loads directly. |
| **SpamAssassin public corpus** | Real emails in raw format, including headers | Needs extra parsing first (headers would otherwise be treated as text). |
| **SMS Spam Collection** ([UCI](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)) | SMS messages, not emails | The Kaggle `spam.csv` version (`v1`, `v2` columns) loads directly. |

### Converting a folder-based dataset (e.g. Enron-Spam)

Enron-Spam is distributed as folders such as `enron1/ham/` and `enron1/spam/`
with one email per text file. Extract the download **inside `datasets/`**
(for example to `datasets/raw/`) so Git ignores it, then run from the project
root:

```bash
python -c "from pathlib import Path; from src.data_preprocessing import convert_labeled_folders_to_csv as convert; convert({Path('datasets/raw/enron1/ham'): 'ham', Path('datasets/raw/enron1/spam'): 'spam'})"
```

This writes `datasets/email_dataset.csv`. Add more folders (`enron2`, …) to the
same mapping to include them. It refuses to overwrite an existing file unless
you pass `overwrite=True`.

### Checking a dataset before training

```bash
python main.py data-info
python main.py data-info --data datasets/other.csv --label-column Class --text-column Body
```

This shows which columns were detected, how many rows were removed and why,
the spam/ham balance and email-length statistics. It does not train anything.

## Expected CSV format

Save your dataset as **`datasets/email_dataset.csv`**:

```csv
label,email_text
ham,"Hi John, please find the meeting agenda attached."
spam,"Congratulations! You have won a prize. Claim your reward now."
```

| Rule | Details |
|------|---------|
| Required columns | One label column and one text column |
| Label column names | `label`, `Category`, `Spam/Ham`, `class`, `v1` — or a 0/1 column named `spam` or `is_spam` (1 = spam) |
| Text column names | `email_text`, `message`, `text`, `email`, `body`, `content`, `v2` |
| Optional subject | A `Subject` column, if present, is placed in front of the body |
| Label values | `spam`, `junk` → spam; `ham`, `legitimate`, `legit`, `not spam`, `not_spam`, `non-spam`, `nonspam` → ham (case-insensitive) |
| Quoting | Text containing commas or line breaks must be in double quotes (pandas and Excel's "Save as CSV" do this automatically) |

Column names are matched case-insensitively. If your columns have other
names, rename them or pass `--label-column` / `--text-column` to
`main.py data-info`. Any label value not listed above stops loading with an
explanation — the code never guesses what an unknown label means.

The label is used **only** as the answer the model learns to predict; it is
never used as an input feature.

## Python and environment requirements

- **Python 3.9 or newer** (check with `python3 --version`)
- pip (included with Python)
- Developed and tested on **macOS**. The code uses only cross-platform
  features (`pathlib`, `sys.executable`), but has not been tested on Windows.

## Virtual environment setup

A virtual environment keeps this project's packages separate from the rest of
your system. Run these commands in the project root folder.

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Windows

```bat
:: Command Prompt
python -m venv .venv
.venv\Scripts\activate.bat
```

```powershell
# PowerShell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

When the environment is active, your prompt starts with `(.venv)` and the
`python` command refers to the environment's Python. On macOS, `python` may
not exist **outside** the environment — use `python3` there.

To leave the environment later, run `deactivate`.

**VS Code:** press `Cmd+Shift+P` (macOS) or `Ctrl+Shift+P` (Windows/Linux),
choose **Python: Select Interpreter**, and pick the `.venv` interpreter.

## Installing dependencies

With the virtual environment active:

```bash
pip install -r requirements.txt
```

## Training the model

Make sure `datasets/email_dataset.csv` exists, then run:

```bash
python -m src.train_model
```

The script prints its progress in six steps:

1. Loads, validates and cleans the dataset; checks that each class has at least 10 examples.
2. Splits the data 80% / 20% (stratified, `random_state=42`).
3. Chooses data-dependent settings (`min_df`, class weighting) and prints them.
4. Runs 5-fold cross-validation on the training set for both models.
5. Trains both models on the full training set and scores them on the test set.
6. Selects the model with the highest cross-validated spam F1-score and saves everything.

### Optional settings

| Option | Default | Meaning |
|--------|---------|---------|
| `--data PATH` | `datasets/email_dataset.csv` | Dataset to train on |
| `--max-features N` | `50000` | Maximum vocabulary size (`0` = no limit) |
| `--ngram-max N` | `2` | Longest word sequence used as a feature |
| `--min-df N` | automatic | Ignore terms appearing in fewer than N training emails (automatic: 2 if there are ≥ 1,000 training emails, otherwise 1) |
| `--no-stop-words` | off | Keep common English words such as "the", "not", "you" |
| `--cv-folds N` | `5` | Cross-validation folds for model selection |
| `--test-size F` | `0.2` | Fraction of data held out for testing |

Example — check whether removing stop words actually helps on your data:

```bash
python -m src.train_model
python -m src.train_model --no-stop-words
```

Compare the printed cross-validation scores and keep the better setting. Each
run overwrites the previous model and reports. `python -m src.train_model --help`
lists all options.

## Evaluating the model

After training:

```bash
python -m src.evaluate_model
```

The evaluation script:

1. Reads the training metadata.
2. Loads the saved model and checks it is the file training produced.
3. Reloads the dataset, checks it has not changed, and re-creates the **exact**
   test set used during training (verified with a fingerprint).
4. Predicts on the test set only and prints accuracy, precision, recall,
   F1-score, the confusion matrix and a classification report.
5. Saves `reports/confusion_matrix.png`, `reports/model_comparison.png` and
   `reports/evaluation_metrics.json`.

If the dataset or the model file changed since training, evaluation stops and
asks you to re-train, because the results would otherwise not be valid.

| Option | Meaning |
|--------|---------|
| `--data PATH` | Use this if you moved the dataset file (its contents must be unchanged) |
| `--model PATH` | Path to the saved model (default: `models/spam_email_model.joblib`) |

## Classifying emails interactively

```bash
python -m src.spam_classifier
```

1. Enter the **subject** (optional — press Enter to skip), or type `exit` to quit.
2. Type or paste the **body**. It can span several lines, including blank
   lines. Finish with a line containing only `END`.
3. The result is shown, and you can classify another email.

Example session:

```
Subject (optional, or type 'exit' to quit): Team meeting moved
Body (type or paste the email; finish with a line containing only END):
Hi all,
The project review is moved to Thursday at 3pm in room 204.
END
----------------------------------------------------------------
Result: LEGITIMATE EMAIL
Model's estimated probabilities (estimates, not guarantees):
  spam              (value from your model)
  legitimate (ham)  (value from your model)
----------------------------------------------------------------
```

**How to read the result**

- **SPAM EMAIL / LEGITIMATE EMAIL** is the class the model considers more likely.
- The **probabilities are the model's own estimates**, not the chance that it
  is correct. Naive Bayes in particular tends to give very confident numbers
  (close to 0% or 100%) even when it is wrong.
- If none of the email's words appear in the model's vocabulary, a note says
  so: the result then mainly reflects how common spam was in the training data.
- An empty body is rejected.

**Demonstration vs. real detection.** Typing a few sample emails into the
classifier is a *demonstration* that the pipeline works. It does **not**
measure how good the model is — for that, use the test-set results from
`python -m src.evaluate_model`, which are computed on hundreds or thousands of
emails the model never saw during training.

To classify a single text without the interactive session:

```bash
python main.py predict "Congratulations! You have won a free prize. Call now."
```

## Using the main menu

```bash
python main.py
```

```
====================================================
  SPAM EMAIL DETECTION USING MACHINE LEARNING
====================================================
  Dataset: datasets/email_dataset.csv (found)
  Model  : models/spam_email_model.joblib (not trained yet)
----------------------------------------------------
  1. Train machine learning models
  2. Evaluate the trained model
  3. Classify an email
  4. Exit
----------------------------------------------------
```

- The header shows whether the dataset and trained model exist.
- Options 1–3 run `python -m src.train_model`, `python -m src.evaluate_model`
  and `python -m src.spam_classifier` with the same Python interpreter, from
  the project root, and return to the menu when they finish.
- If the dataset or model needed for an option is missing, the menu explains
  what to do instead of starting it.
- Option 4 (or Ctrl-C / Ctrl-D) exits.

### Direct commands

| Command | What it does |
|---------|--------------|
| `python main.py` | Opens the menu |
| `python main.py data-info` | Prints dataset statistics |
| `python main.py train` | Same as `python -m src.train_model` (default settings) |
| `python main.py evaluate` | Same as `python -m src.evaluate_model` |
| `python main.py predict "text"` | Classifies one email body |

---

## How it works: concepts explained

### TF-IDF

A classifier needs numbers, not text. **TF-IDF** (Term Frequency – Inverse
Document Frequency) gives each word in an email a score:

- **Term frequency (TF):** how often the word appears in *this* email.
- **Inverse document frequency (IDF):** how *rare* the word is across all
  training emails. Words found in almost every email (such as "the") get a low
  weight; distinctive words get a higher weight.

TF × IDF is high for words that are frequent in one email but uncommon
overall — exactly the words that say something about it. Each email becomes a
long vector of these scores (one entry per vocabulary term).

Settings used in this project:

- **Text cleaning** (`clean_text`): lowercases the text and replaces URLs,
  email addresses and numbers with the tokens `urltoken`, `emailtoken` and
  `numtoken`. They are replaced rather than deleted, because *the presence* of
  a link or phone number is a useful spam signal even though each specific
  value is rare.
- **Tokens:** words of two or more characters, plus `!` and currency symbols
  (`$ £ €`), which are common in spam.
- **N-grams `(1, 2)`:** single words and pairs of neighbouring words, so
  "click here" is a feature as well as "click" and "here".
- **Stop words:** common English words are removed by default (switch off with
  `--no-stop-words` and compare). Be aware that scikit-learn's English list
  also contains words that can matter for spam, such as *call*, *now*, *not*,
  *you*, *your*, *please*, *get* and *bill* — so "call now" is reduced to
  nothing. Whether removing stop words helps is therefore an empirical
  question: train both ways and compare the cross-validated scores.
- **`sublinear_tf=True`:** uses 1 + log(count), so a word repeated 50 times
  does not dominate.

The vectorizer is **fitted on the training set only**. It learns its
vocabulary and IDF weights from training emails, and test emails are only
transformed with what was learned. This prevents *data leakage*.

### Multinomial Naive Bayes

Naive Bayes applies Bayes' theorem:

> P(spam | words) ∝ P(spam) × P(word₁ | spam) × P(word₂ | spam) × …

- **P(spam)** is how common spam is in the training data (the *prior*).
- **P(word | spam)** is learned from how strongly each word is associated with spam.
- It is "naive" because it assumes words occur independently of each other,
  which is not true in real language — but it works surprisingly well for text.
- **Laplace smoothing** (`alpha=1.0`) stops a word that never appeared in spam
  during training from forcing the spam probability to zero.

It is fast, needs little data and is a classic baseline for spam filtering.
Its probability estimates tend to be overconfident.

### Logistic Regression

Logistic Regression learns a **weight for every feature**. For a new email it
computes a weighted sum of its TF-IDF values and passes it through the
*sigmoid* function, which turns any number into a probability between 0 and 1:

> P(spam) = 1 / (1 + e^−(w₁x₁ + w₂x₂ + … + b))

Words that indicate spam get positive weights; words that indicate ham get
negative weights. Unlike Naive Bayes, it does not assume features are
independent, and its probabilities are usually better calibrated.

**Imbalanced data:** if the smaller class makes up less than 40% of the
training data, the project sets `class_weight="balanced"`, which makes mistakes
on the smaller class count more so the model does not simply ignore it.

### Train-test split and model selection

The dataset is split once:

- **80% training set** — used to learn and to choose between the models.
- **20% test set** — put aside and used **only once**, for the final evaluation.

Details:

- **Stratified:** both sets keep the same spam/ham proportions as the full dataset.
- **Reproducible:** `random_state=42` gives the same split every time.
- **Model selection uses 5-fold cross-validation on the training set**: the
  training set is divided into 5 parts; each part takes a turn as a validation
  set while the model is trained on the other 4. The model with the higher
  average **spam F1-score** is selected (ties → higher spam precision → the
  simpler Naive Bayes). Because the test set plays no part in this choice, its
  scores are an honest estimate of performance on new emails.
- **Exact duplicates are removed before splitting**, so an identical email
  with the same label cannot appear in both the training and the test set.
  (Identical texts with *different* labels are reported but kept for you to review.)

### Evaluation metrics

Spam is the **positive class** (the thing being detected). Each test email
falls into one cell of the **confusion matrix**:

|                     | Predicted ham | Predicted spam |
|---------------------|---------------|----------------|
| **Actually ham**    | True negative (TN) | False positive (FP) — legitimate email flagged as spam |
| **Actually spam**   | False negative (FN) — spam that got through | True positive (TP) |

| Metric | Formula | Question it answers |
|--------|---------|---------------------|
| **Accuracy** | (TP + TN) / all | What share of all emails was classified correctly? |
| **Spam precision** | TP / (TP + FP) | Of the emails flagged as spam, how many really were spam? Low precision = legitimate emails lost to the spam folder. |
| **Spam recall** | TP / (TP + FN) | Of all real spam, how much was caught? Low recall = spam reaching the inbox. |
| **Spam F1-score** | 2 × P × R / (P + R) | One number balancing precision and recall; high only if both are high. |
| **Ham precision / recall** | Same formulas with ham as the positive class | How trustworthy a "legitimate" verdict is / how many legitimate emails were kept out of spam. |

**Why not just accuracy?** If 87% of emails are ham, a "model" that labels
everything as ham scores 87% accuracy while catching no spam at all. Precision,
recall and F1 reveal this.

**Precision vs. recall trade-off:** a stricter model flags less (higher
precision, lower recall); a more aggressive one catches more spam but makes
more false alarms. In email filtering, false positives (losing a real email)
are usually considered worse, which is why spam precision breaks ties during
model selection.

The **classification report** shows these metrics for both classes, plus
*support* (number of test emails per class) and macro/weighted averages.

## Generated reports and model files

None of these files exist until you run training and evaluation. They are
ignored by Git (see [Uploading to GitHub](#uploading-to-github)).

| File | Created by | Contents |
|------|------------|----------|
| `models/spam_email_model.joblib` | training | The selected complete pipeline (TF-IDF vectorizer + classifier) |
| `models/spam_email_model_metadata.json` | training | Everything needed to reproduce the run: dataset path and SHA-256 fingerprint, rows removed during cleaning, split settings and test-set fingerprint, all TF-IDF and classifier settings, cross-validation and test metrics for both models, model-file fingerprint, library versions |
| `reports/model_comparison.csv` | training | One row per model: cross-validation scores, test-set accuracy, precision, recall, F1, confusion-matrix counts, and which model was selected |
| `reports/confusion_matrix.png` | evaluation | Heatmap of the confusion matrix with counts and per-class percentages |
| `reports/model_comparison.png` | evaluation | Bar chart comparing both models' test-set accuracy and spam precision, recall and F1 |
| `reports/evaluation_metrics.json` | evaluation | All metrics, the confusion matrix and the full classification report |

**Model file safety:** joblib files can execute code when loaded. The
classifier and evaluation scripts only load the model if its SHA-256
fingerprint matches the one recorded by training. Never load `.joblib` files
from untrusted sources.

**Library versions:** load a model with the same scikit-learn and joblib
versions that trained it. If they differ, loading fails with a message naming
both versions; re-run training in the current environment.

## Limitations

- **Predictions are not guarantees.** The model can be wrong, and its
  probabilities are estimates, not certainties.
- **It only knows its training data.** Spam styles that are absent from the
  dataset (for example, modern phishing if trained on 2000s email) may be missed.
- **Text only.** It does not use sender addresses, email headers, links'
  real destinations, attachments, images or HTML structure — signals real
  spam filters rely on heavily.
- **Bag-of-words features.** TF-IDF ignores word order beyond word pairs and
  does not understand meaning, so rephrased or deliberately misspelled spam
  can slip through.
- **English-focused.** The stop-word list and tokenisation assume English.
- **Two classes only.** It does not distinguish phishing, scams, promotions
  or newsletters.
- **Static.** The model does not learn from new emails after training; it must
  be re-trained on updated data.
- **Small datasets** give unreliable results; the code requires at least 10
  examples per class, but hundreds or thousands are needed for a useful model.
- **Not tested on Windows**, although only cross-platform features are used.

## Possible future improvements

- Hyperparameter tuning (e.g. `GridSearchCV` over `alpha`, `C`, n-gram range)
  inside the cross-validation.
- Additional models such as Linear SVM or Complement Naive Bayes.
- Probability calibration (`CalibratedClassifierCV`) for more trustworthy estimates.
- Adjustable decision threshold and precision-recall curves, to trade recall
  for fewer false positives.
- Parsing raw email formats (headers, HTML, attachments) and using header
  features such as sender domain.
- Evaluating on a second, more recent dataset to measure how well the model
  generalises.
- Automated unit tests and continuous integration.
- Transformer-based models (e.g. fine-tuned BERT) for comparison.

## Uploading to GitHub

The `.gitignore` file keeps local and generated files out of the repository:

| Committed | Kept local (ignored) |
|-----------|----------------------|
| `main.py`, `src/`, `requirements.txt`, `README.md`, `.gitignore` | Contents of `datasets/`, `models/` and `reports/` |
| `datasets/.gitkeep`, `models/.gitkeep`, `reports/.gitkeep` (so the folders exist after cloning) | `.venv/`, `__pycache__/`, `*.pyc`, `.DS_Store`, `.vscode/`, `.idea/`, temporary and log files |

Datasets are excluded because of their size and licences; models and reports
because they are generated and can be re-created. Anyone cloning the
repository therefore has to add a dataset and run training and evaluation.

### Steps

1. Create an **empty** repository on GitHub (no README or .gitignore, since
   this project already has them).
2. In the project root:

```bash
git init
git add .
git status            # check: no dataset, model, .venv or report files listed
git commit -m "Spam email detection using machine learning"
git branch -M main
git remote add origin https://github.com/<your-username>/<repository-name>.git
git push -u origin main
```

If you want reviewers to see your charts on GitHub, add them explicitly
(`-f` overrides `.gitignore`) and mention them in this README:

```bash
git add -f reports/confusion_matrix.png reports/model_comparison.png
git commit -m "Add evaluation charts"
git push
```

Do not commit the dataset unless its licence explicitly allows redistribution.

## Dataset licensing and attribution

This repository does not contain or redistribute any dataset. When you use a
public dataset:

- **Read its licence or terms of use** before using it, and especially before
  sharing it or anything derived from it.
- **Cite it** in your report and, if you publish results, in this README.
- Commonly cited references for the datasets mentioned above:
  - **Enron-Spam:** V. Metsis, I. Androutsopoulos and G. Paliouras, "Spam
    Filtering with Naive Bayes – Which Naive Bayes?", *Proceedings of the 3rd
    Conference on Email and Anti-Spam (CEAS)*, 2006.
  - **SMS Spam Collection:** T. A. Almeida, J. M. Gómez Hidalgo and
    A. Yamakami, "Contributions to the Study of SMS Spam Filtering: New
    Collection and Results", *Proceedings of the 2011 ACM Symposium on
    Document Engineering (DocEng)*, 2011. Published on the UCI Machine
    Learning Repository under CC BY 4.0.
  - **SpamAssassin public corpus:** provided by the Apache SpamAssassin
    project; check its accompanying readme for usage conditions.
- Kaggle copies of these datasets are uploaded by individual users; check the
  licence stated on the specific Kaggle page and credit the original authors.
- Email datasets contain real people's messages. Use them only for research
  and education, and do not publish individual emails.
