import nltk
# nltk.download('stopwords')
# nltk.download('punkt')
# nltk.download('wordnet')

import re
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score)
import pickle

import matplotlib.pyplot as plt
from wordcloud import WordCloud

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    """Full cleaning pipeline for a single tweet."""
    # 1. Convert to string and lowercase
    text = str(text).lower()

    # 2. Remove URLs (http, https, www)
    text = re.sub(r'http\S+|www\.\S+', '', text)

    # 3. Remove @mentions and #hashtags
    text = re.sub(r'@\w+|#\w+', '', text)

    # 4. Remove punctuation and numbers
    text = re.sub(r'[^a-z\s]', '', text)

    # 5. Tokenise (split into words)
    words = text.split()

    # 6. Remove stopwords and short words
    words = [w for w in words
             if w not in stop_words and len(w) > 2]

    # 7. Lemmatise (reduce to root form: "running" → "run")
    words = [lemmatizer.lemmatize(w) for w in words]

    # 8. Rejoin into a single string
    return ' '.join(words)


# Apply to the full dataframe
df = pd.read_csv(
    'data/twitter_training.csv',
    header=None,
    names=['id', 'entity', 'sentiment', 'text']
)

# Remove rows with missing text
df = df.dropna(subset=['text'])

# Apply cleaning function
df['clean_text'] = df['text'].apply(clean_text)

# Remove rows where cleaning left an empty string
df = df[df['clean_text'].str.len() > 0]

print(f"Rows after cleaning: {len(df):,}")
df[['text', 'clean_text']].head(5)


from textblob import TextBlob

def get_polarity(text):
    return TextBlob(text).sentiment.polarity

def classify_polarity(score):
    if score > 0.1:
        return 'Positive'
    elif score < -0.1:
        return 'Negative'
    else:
        return 'Neutral'

df['polarity']     = df['clean_text'].apply(get_polarity)
df['tb_predicted'] = df['polarity'].apply(classify_polarity)

# Evaluate baseline accuracy (exclude Irrelevant)
from sklearn.metrics import accuracy_score

filtered = df[df['sentiment'] != 'Irrelevant'].copy()
baseline_acc = accuracy_score(
    filtered['sentiment'], filtered['tb_predicted'])

print(f"TextBlob baseline accuracy: {baseline_acc:.1%}")
# Typical output: ~55-65% — this is your number to beat


# Use only the 3 sentiment classes (drop Irrelevant)
df_model = df[df['sentiment'].isin(
    ['Positive', 'Negative', 'Neutral'])
].copy()

X = df_model['clean_text']
y = df_model['sentiment']

# ── 1. Train / test split (80% train, 20% test) ─
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Training: {len(X_train):,} | Test: {len(X_test):,}")

# ── 2. TF-IDF vectorisation ──────────────────
tfidf = TfidfVectorizer(
    max_features=10000,    # top 10K words by TF-IDF score
    ngram_range=(1, 2),   # unigrams + bigrams ("not good")
    min_df=3              # ignore words appearing < 3 times
)

X_train_v = tfidf.fit_transform(X_train)
X_test_v  = tfidf.transform(X_test)

# ── 3. Train model ───────────────────────────
model = LogisticRegression(
    max_iter=1000,
    C=1.0,          # regularisation strength (default)
    class_weight='balanced'  # handles class imbalance
)
model.fit(X_train_v, y_train)

# ── 4. Evaluate ──────────────────────────────
y_pred = model.predict(X_test_v)
acc    = accuracy_score(y_test, y_pred)

print(f"\n✓ Model accuracy: {acc:.1%}")
print("\nDetailed report:")
print(classification_report(y_test, y_pred))

# ── 5. Save model for the Streamlit app ─────
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)
with open('tfidf.pkl', 'wb') as f:
    pickle.dump(tfidf, f)

brand_sent = df_model.groupby(['entity', 'sentiment']).size()\
                     .unstack(fill_value=0)

brand_sent_pct = brand_sent.div(brand_sent.sum(axis=1), axis=0) * 100

ax = brand_sent_pct.plot(
    kind='barh', stacked=True, figsize=(12, 8),
    color={'Positive': '#5CF5C0',
           'Negative': '#F5855C',
           'Neutral' : '#888884'})

ax.set_title('Sentiment breakdown by brand (%)', pad=15)
ax.set_xlabel('Percentage of tweets')
ax.set_ylabel('')
ax.legend(loc='lower right')
plt.tight_layout()
plt.savefig('charts/brand_sentiment.png', dpi=150)
plt.show()

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for ax, sentiment, color in zip(
    axes,
    ['Positive', 'Neutral', 'Negative'],
    ['#5CF5C0', '#888884', '#F5855C']
):
    words = ' '.join(
        df_model[df_model['sentiment'] == sentiment]['clean_text'])

    wc = WordCloud(
        width=600, height=300,
        background_color='white',
        colormap='Greens' if sentiment == 'Positive'
                 else ('Oranges' if sentiment == 'Negative'
                       else 'Greys')
    ).generate(words)

    ax.imshow(wc, interpolation='bilinear')
    ax.set_title(f'{sentiment} tweets', fontsize=14)
    ax.axis('off')

plt.suptitle('Most common words by sentiment class', y=1.02)
plt.savefig('charts/wordclouds.png', dpi=150, bbox_inches='tight')
plt.show()

cm     = confusion_matrix(y_test, y_pred)
labels = ['Negative', 'Neutral', 'Positive']

fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(
    cm, annot=True, fmt='d',
    xticklabels=labels, yticklabels=labels,
    cmap='YlOrBr', ax=ax
)
ax.set_title('Confusion matrix — ML model predictions')
ax.set_xlabel('Predicted')
ax.set_ylabel('Actual')
plt.tight_layout()
plt.savefig('charts/confusion_matrix.png', dpi=150)
plt.show()