import pandas as pd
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

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=8,
    random_state=42
)

model.fit(X, y)

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

print(
    importance.sort_values(
        by="Importance",
        ascending=False
    )
)