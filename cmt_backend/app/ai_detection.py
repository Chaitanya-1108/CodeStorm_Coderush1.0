from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch

def detect_ai_text(text):
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    inputs = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        loss = model(**inputs, labels=inputs["input_ids"]).loss
    perplexity = torch.exp(loss).item()
    return "Likely AI-generated" if perplexity < 20 else "Likely human-written"
