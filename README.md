📰 Fake News Detection System
📌 Overview

This project is a Machine Learning-based Fake News Detection system built using Python, Scikit-learn, and Flask.

The application analyzes the textual content of a news article and predicts whether it is Real or Fake based on patterns learned from a labeled dataset.

The model achieves approximately 98% accuracy on the test dataset.

⚠️ Note: This system detects linguistic and stylistic patterns. It is not a real-time fact-checking engine.

🚀 Features

Text-based fake news classification

Machine Learning model using TF-IDF + Logistic Regression

Flask-based web interface

Confidence score for predictions

Clean and simple UI

🛠️ Tech Stack

Python 3.x

Pandas

NumPy

Scikit-learn

NLTK

Flask

HTML + CSS

📊 Model Details

The model was trained using:

TF-IDF Vectorization for text feature extraction

Logistic Regression for classification

75% Training / 25% Testing split

Evaluation Metrics

Accuracy: ~98%

Precision: ~0.99

Recall: ~0.99

The model was trained on a labeled dataset containing real and fake news articles.

📂 Project Structure
fake-news-detection/
│
├── Fake.csv
├── True.csv
├── train_model.py
├── model.pkl
├── vectorizer.pkl
├── app.py
└── templates/
      └── index.html
      
⚙️ Installation & Setup

1️⃣ Clone the Repository
git clone <your-repo-link>

cd fake-news-detection

2️⃣ Install Required Packages

pip install pandas numpy scikit-learn nltk flask

3️⃣ Train the Model (Optional if model.pkl exists)
python train_model.py

4️⃣ Run the Flask App
python app.py

Open your browser and visit:

http://127.0.0.1:5000/
🧠 How It Works

User enters news text in the web interface.

Text is cleaned and preprocessed.

TF-IDF converts text into numerical features.

The trained Logistic Regression model predicts:

Real News

Fake News

The result with confidence score is displayed.

⚠️ Limitations

The model detects writing style patterns, not factual correctness.

Performance may vary on news from regions not included in the training dataset.

Not suitable for production-level fact verification.

📌 Future Improvements

Use BERT or transformer-based models

Improve UI with Bootstrap or React

Deploy to cloud (Render / Railway / AWS)

Add API endpoint for mobile apps

Include multi-language support

🎯 Learning Outcomes

This project demonstrates:

Natural Language Processing (NLP)

Text preprocessing

Feature engineering using TF-IDF

Model training and evaluation

Deploying ML models using Flask

👨‍💻 Author
Adhnan Mundampra
Adithyan V S
Nidhin Gireesh
