import spacy
nlp = spacy.load("en_core_web_sm")

def extract_features(text):
    doc = nlp(text)
    avg_len = sum(len(sent) for sent in doc.sents) / len(list(doc.sents))
    pos_freq = {}
    for token in doc:
        pos_freq[token.pos_] = pos_freq.get(token.pos_, 0) + 1
    return {"avg_len": avg_len, "pos_freq": pos_freq}

def compare_style(student_id, new_text):
    new_features = extract_features(new_text)
    old_features = load_student_profile(student_id)
    if not old_features:
        return "No profile found"
    deviation = abs(new_features["avg_len"] - old_features["avg_len"])
    return "Inconsistent" if deviation > 5 else "Consistent"
