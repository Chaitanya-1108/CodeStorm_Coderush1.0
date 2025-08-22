from flask import Flask, request, jsonify
import joblib

app = Flask(__name__)

# Load model + vectorizer
model = joblib.load("cmt_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

@app.route('/')
def home():
    return "Welcome to my ML API!"

if __name__ == '__main__':
    app.run(debug=True)
    
@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    text = data["content"]

    vec = vectorizer.transform([text])
    probs = model.predict_proba(vec)[0]
    labels = model.classes_

    # Make dictionary {label: probability}
    result = {label: float(prob) for label, prob in zip(labels, probs)}

    return jsonify(result)

if __name__ == "__main__":
    app.run(debug=True)
