"""Train and save the clause risk classifier."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "clauses.csv"
MODEL_PATH = BASE_DIR / "ml" / "clause_risk_model.pkl"
LABELS = ["Safe", "Caution", "Red Flag"]
SEED = 42


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH).dropna(subset=["clause", "risk_level"])
    df = df.drop_duplicates(subset="clause")
    unknown = set(df["risk_level"]) - set(LABELS)
    if unknown:
        raise ValueError(f"Unknown risk levels in dataset: {unknown}")
    return df


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])


def main() -> None:
    df = load_data()
    x_train, x_test, y_train, y_test = train_test_split(
        df["clause"], df["risk_level"],
        test_size=0.2, stratify=df["risk_level"], random_state=SEED,
    )

    model = build_pipeline().fit(x_train, y_train)
    predicted = model.predict(x_test)

    print(f"Accuracy: {accuracy_score(y_test, predicted):.3f}\n")
    print(classification_report(y_test, predicted, labels=LABELS, zero_division=0))

    matrix = pd.DataFrame(
        confusion_matrix(y_test, predicted, labels=LABELS),
        index=[f"actual {label}" for label in LABELS],
        columns=LABELS,
    )
    print(matrix.to_string())

    # A 30-row test set is noisy, so report cross-validation alongside it.
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = cross_val_score(build_pipeline(), df["clause"], df["risk_level"], cv=folds)
    print(f"\n5-fold accuracy: {scores.mean():.3f} +/- {scores.std():.3f}")

    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()