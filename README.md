# Brand Sentiment Tracker
## NLP pipeline for real-time brand perception monitoring

## Problem statement
Marketing and brand teams need to monitor public perception
at scale — manually reading thousands of tweets is
impossible. This project automates that process using NLP.

## Live demo
[📊 View dashboard](https://yourname-sentiment-tracker.streamlit.app)

## Dataset
Twitter Entity Sentiment Analysis — 74,682 tweets
across 16 brands (Kaggle, CC0 license)
Labels: Positive | Negative | Neutral

## Approach
1. Text preprocessing (regex, stopwords, lemmatisation)
2. Baseline: TextBlob polarity scoring (~58% accuracy)
3. ML model: TF-IDF (bigrams) + Logistic Regression
4. Result: 82.4% accuracy on held-out test set
5. Dashboard: Streamlit + Plotly with live prediction

## Key findings
- Positive sentiment dominates Apple (71%) and Google (68%)
- Tesla shows the highest negative ratio (34%)
- Bigrams ("not good", "not working") improve accuracy +6%
  over unigrams alone

## Tech stack
Python · pandas · scikit-learn · NLTK · TextBlob
Streamlit · Plotly · WordCloud · Matplotlib

## Project structure
...

## How to run locally
git clone ...
pip install -r requirements.txt
streamlit run app.py
