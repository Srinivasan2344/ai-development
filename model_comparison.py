import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Generate Dataset
n = 4000
rng = np.random.default_rng(42)

df = pd.DataFrame({
    "experience": rng.integers(0, 16, n),
    "skill_match": rng.integers(40, 101, n),
    "certifications": rng.integers(0, 11, n),
    "education_score": rng.integers(1, 6, n),
    "interview_score": rng.integers(40, 101, n)
})

# Create target
df["selected"] = (
    (
        (df["skill_match"] >= 70) &
        (df["interview_score"] >= 65) &
        (df["experience"] >= 3)
    )
).astype(int)

# Add 15% noise to avoid overfitting
noise_idx = rng.choice(
    df.index,
    size=int(0.15 * n),
    replace=False
)

df.loc[noise_idx, "selected"] = (
    1 - df.loc[noise_idx, "selected"]
)

# Save dataset
df.to_csv("candidate_dataset_realistic.csv", index=False)

# Features & Target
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

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=8,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42
    )
}

print("\n===== MODEL COMPARISON =====\n")

for name, model in models.items():

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print(f"{name}: {accuracy:.4f}")