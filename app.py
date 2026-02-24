from flask import Flask, render_template, request
import pickle
import re

app = Flask(__name__)

# Load model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'\W', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    input_text = request.form['news']

    cleaned = clean_text(input_text)
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)
    probability = model.predict_proba(vectorized)

    if prediction[0] == 1:
        result = f"Real News (Confidence: {probability[0][1]*100:.2f}%)"
    else:
        result = f"Fake News (Confidence: {probability[0][0]*100:.2f}%)"

    return render_template('index.html', prediction_text=result)

if __name__ == "__main__":
    app.run(debug=True)