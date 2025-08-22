import joblib
from flask import Flask, request, jsonify
from flask_cors import CORS
import sqlite3
import os

app = Flask(__name__)
CORS(app)

# Paths
MODEL_PATH = os.path.join(os.path.dirname(__file__), "../models/cmt_model.pkl")
VECT_PATH = os.path.join(os.path.dirname(__file__), "../models/vectorizer.pkl")
DB_PATH = os.path.join(os.path.dirname(__file__), "../data/cmt.db")

# Load model + vectorizer
model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECT_PATH)

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.json
    text = data.get("content", "")

    # Transform text for ML model
    vec = vectorizer.transform([text])
    probs = model.predict_proba(vec)[0]
    labels = model.classes_

    # Detailed probabilities
    full_model_probs = {label: float(prob*100) for label, prob in zip(labels, probs)}

    # Generate basic scores
    originality_score = max(50, 100 - len(text)//100)
    ai_probability = full_model_probs.get("AI", 10)
    plagiarism_risk = 15 if "the" in text.lower() else 5

    # Save submission
    conn = get_db()
    conn.execute(
        "INSERT INTO submissions (paper_title, content, originality_score, ai_probability, plagiarism_risk) VALUES (?, ?, ?, ?, ?)",
        (data.get("paper_title", "Untitled"), text, originality_score, ai_probability, plagiarism_risk)
    )
    conn.commit()

    return jsonify({
        "originality_score": originality_score,
        "ai_probability": ai_probability,
        "plagiarism_risk": plagiarism_risk,
        "full_model_probs": full_model_probs
    })

@app.route("/")
def home():
    return "Flask backend is running!"

if __name__ == "__main__":
    app.run(debug=True, port=8000)
