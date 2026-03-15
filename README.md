# 🧠 SentiScan — AI-Powered Sentiment Analysis Dashboard

> Analyse text sentiment instantly using state-of-the-art NLP — built with DistilBERT and Streamlit.

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-orange?logo=huggingface)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red?logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📌 Overview

**SentiScan** is an AI-powered sentiment analysis web app that classifies any English text — product reviews, tweets, customer feedback, news headlines — as **Positive**, **Negative**, or **Neutral**, along with a confidence score.

Built as an internship project to demonstrate real-world application of Natural Language Processing (NLP) and transformer-based machine learning models.

---

## ✨ Features

| Feature | Description |
|---|---|
| 🔍 Single Text Analysis | Paste any text and get instant sentiment + confidence gauge |
| 📂 Bulk Analysis | Paste multiple lines or upload a CSV for batch processing |
| 📊 Visual Charts | Pie chart, histogram, and confidence distribution |
| ☁️ Word Clouds | Visual word clouds for positive and negative texts |
| ⬇️ Export | Download results as CSV |
| 🕐 History Log | Session history of all past analyses |
| ⚙️ Confidence Threshold | Adjustable sensitivity slider in sidebar |

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.8+ |
| NLP Model | DistilBERT (distilbert-base-uncased-finetuned-sst-2-english) |
| ML Framework | HuggingFace Transformers |
| UI Framework | Streamlit |
| Data Processing | Pandas |
| Visualizations | Plotly, Matplotlib |
| Word Cloud | WordCloud library |

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/sentiscan.git
cd sentiscan
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the app

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

---

## 📦 Requirements

```
streamlit>=1.28.0
transformers>=4.35.0
torch>=2.0.0
pandas>=2.0.0
plotly>=5.15.0
matplotlib>=3.7.0
wordcloud>=1.9.0
```

> Install all at once: `pip install -r requirements.txt`

---

## 📁 Project Structure

```
sentiscan/
│
├── app.py               # Main Streamlit application
├── requirements.txt     # Python dependencies
├── README.md            # Project documentation
│
├── sample_data/
│   └── reviews.csv      # Sample CSV for testing bulk analysis
│
└── screenshots/
    └── dashboard.png    # App screenshot
```

---

## 🧠 How It Works

```
User Input (text / CSV)
       ↓
  Preprocessing
  (clean & tokenize)
       ↓
  DistilBERT Model
  (transformer inference)
       ↓
  Sentiment Classifier
  (POSITIVE / NEGATIVE / NEUTRAL)
       ↓
  Streamlit Dashboard
  (charts, tables, export)
```

**Model:** `distilbert-base-uncased-finetuned-sst-2-english`
- Fine-tuned on the Stanford Sentiment Treebank (SST-2) dataset
- ~97% accuracy on benchmark tests
- 40% smaller and 60% faster than BERT while retaining 97% of its language understanding

---

## 📊 Sample Use Cases

1. **Product Reviews** — Analyze Amazon/Flipkart reviews at scale
2. **Social Media Monitoring** — Track brand sentiment from tweets
3. **Employee Feedback** — Understand morale from survey responses
4. **Customer Support** — Auto-prioritize negative support tickets
5. **News Sentiment** — Gauge public opinion on events or policies

---

## 🗂️ Sample CSV Format

Your CSV must have a column named `text` (case-insensitive):

```csv
text
"This product is absolutely amazing, highly recommend!"
"Worst purchase I ever made, complete waste of money."
"It's decent, nothing special but does the job."
```

---

## 🙋 Author

**Your Name**
Internship Project — [Company Name]
[your.email@example.com]

---

## 📄 License

This project is licensed under the MIT License.
