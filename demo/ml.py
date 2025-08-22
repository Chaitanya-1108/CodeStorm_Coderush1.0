import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import joblib

# Load datasets
files = {
    "ai": "ai_written.xlsx",
    "human": "human_written.xlsx",
    "plagiarized": "plagiarized.xlsx",
    "translated": "translated.xlsx"
}

dataframes = []
for label, file in files.items():
    df = pd.read_excel(file)
    df["label"] = label
    df.rename(columns={df.columns[0]: "text"}, inplace=True)
    dataframes.append(df)

data = pd.concat(dataframes, ignore_index=True)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(data["text"], data["label"], test_size=0.2, random_state=42)

# TF-IDF
vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Logistic Regression with probability output
model = LogisticRegression(max_iter=300)
model.fit(X_train_vec, y_train)

# Predictions with probability
probs = model.predict_proba(X_test_vec)
labels = model.classes_

for text, p in zip(X_test[:5], probs[:5]):  # show first 5 predictions
    print(f"\nText: {text[:80]}...")
    for label, score in zip(labels, p):
        print(f"   {label}: {score*100:.2f}%")

# Save model
joblib.dump(model, "cmt_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")
