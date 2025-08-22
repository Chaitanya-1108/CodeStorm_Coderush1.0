from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from langdetect import detect
from transformers import MarianMTModel, MarianTokenizer

def translate_to_english(text):
    lang = detect(text)
    if lang == "en":
        return text
    model_name = f"Helsinki-NLP/opus-mt-{lang}-en"
    tokenizer = MarianTokenizer.from_pretrained(model_name)
    model = MarianMTModel.from_pretrained(model_name)
    inputs = tokenizer(text, return_tensors="pt", truncation=True)
    translated = model.generate(**inputs)
    return tokenizer.decode(translated[0], skip_special_tokens=True)

def check_plagiarism(text):
    text = translate_to_english(text)
    corpus = load_corpus()
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform([text] + corpus)
    scores = cosine_similarity(vectors[0:1], vectors[1:])
    return [corpus[i] for i, score in enumerate(scores[0]) if score > 0.7]
