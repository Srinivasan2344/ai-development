import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv("candidate_dataset_realistic.csv")

X = df[
    [
        "experience",
        "skill_match",
        "certifications",
        "education_score",
        "interview_score"
    ]
]

y = df["selected"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=8,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42
)

model.fit(X_train, y_train)

joblib.dump(model, "candidate_model.pkl")

print("Model Saved Successfully")

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

y_pred = model.predict(X_test)

print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("F1 Score :", f1_score(y_test, y_pred))

import pdfplumber
from pathlib import Path
from pdfplumber.utils import exceptions as pdfplumber_exceptions

def extract_resume_text(pdf_path):
    file_path = Path(pdf_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Resume file not found: {file_path}")

    if file_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a PDF file, got '{file_path.suffix}' for {file_path}")

    text = ""
    try:
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                text += page.extract_text() or ""
    except pdfplumber_exceptions.PdfminerException as exc:
        raise ValueError(f"Invalid or corrupted PDF: {file_path}") from exc

    return text
