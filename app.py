
from flask import Flask, render_template, request, jsonify
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

app = Flask(__name__)

# Load pretrained or fine-tuned BERT model
MODEL_NAME = "nlptown/bert-base-multilingual-uncased-sentiment"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    text = data['text']

    # Tokenize and predict
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    outputs = model(**inputs)
    probs = torch.nn.functional.softmax(outputs.logits, dim=-1)[0]
    pred = torch.argmax(probs).item()

    # Map model output to custom sentiment labels
    if pred in [4, 5]:
        sentiment = "Positive"
    elif pred in [0, 1]:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"

    # Convert tensor probabilities to list of floats
    probs = probs.tolist()
    return jsonify({
        "sentiment": sentiment,
        "probabilities": probs  # for chart display
    })

if __name__ == '__main__':
    app.run(debug=True)
