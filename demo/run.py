import joblib

# Load trained model + vectorizer
model = joblib.load("cmt_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Take input from user
text = input("Enter research paper text: ")

# Transform text
vec = vectorizer.transform([text])

# Get probabilities
probs = model.predict_proba(vec)[0]
labels = model.classes_

# Show results
print("\nPrediction Results:")
for label, prob in zip(labels, probs):
    print(f"{label}: {prob*100:.2f}%")
