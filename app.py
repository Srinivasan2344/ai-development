from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI()

model = joblib.load("candidate_model.pkl")

class Candidate(BaseModel):
    experience: int
    skill_match: int
    certifications: int
    education_score: int
    interview_score: int

@app.get("/")
def home():
    return {
        "message": "AI Recruitment Assistant Running"
    }

@app.post("/predict")
def predict(candidate: Candidate):

    features = [[
        candidate.experience,
        candidate.skill_match,
        candidate.certifications,
        candidate.education_score,
        candidate.interview_score
    ]]

    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0][1]

    return {
        "prediction": "Selected" if prediction == 1 else "Rejected",
        "selection_probability": round(probability * 100, 2)
    }