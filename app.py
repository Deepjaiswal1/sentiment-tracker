
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pickle, re
from textblob import TextBlob
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import nltk
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

# ── Page config ──────────────────────────────
st.set_page_config(
    page_title="Brand Sentiment Tracker",
    page_icon="📊", layout="wide")

st.title("📊 Brand Sentiment Tracker")
st.markdown("Sentiment analysis of 74K real tweets across 16 brands")

# ── Load data and model ───────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv(
        'data/twitter_training.csv', header=None,
        names=['id', 'entity', 'sentiment', 'text'])
    return df[df['sentiment'] != 'Irrelevant']

@st.cache_resource
def load_model():
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('tfidf.pkl', 'rb') as f:
        tfidf = pickle.load(f)
    return model, tfidf

df    = load_data()
model, tfidf = load_model()

# ── Sidebar filters ───────────────────────────
st.sidebar.header("Filters")
brands   = ["All brands"] + sorted(df['entity'].unique().tolist())
selected = st.sidebar.selectbox("Select brand", brands)
sentiments = st.sidebar.multiselect(
    "Sentiment classes",
    ["Positive", "Neutral", "Negative"],
    default=["Positive", "Neutral", "Negative"])

filtered = df[df['sentiment'].isin(sentiments)]
if selected != "All brands":
    filtered = filtered[filtered['entity'] == selected]

# ── KPI metrics row ───────────────────────────
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total tweets", f"{len(filtered):,}")
col2.metric("Positive",
    f"{(filtered['sentiment']=='Positive').mean():.1%}")
col3.metric("Negative",
    f"{(filtered['sentiment']=='Negative').mean():.1%}")
col4.metric("Neutral",
    f"{(filtered['sentiment']=='Neutral').mean():.1%}")

st.divider()

# ── Charts row ────────────────────────────────
c1, c2 = st.columns(2)

with c1:
    fig1 = px.pie(filtered, names='sentiment',
        title=f"Sentiment breakdown — {selected}",
        color='sentiment',
        color_discrete_map={
            'Positive': '#2ecc71',
            'Negative': '#e74c3c',
            'Neutral' : '#95a5a6'})
    st.plotly_chart(fig1, use_container_width=True)

with c2:
    top_brands = df.groupby(['entity', 'sentiment']).\
        size().reset_index(name='count')
    fig2 = px.bar(top_brands, x='count', y='entity',
        color='sentiment', orientation='h',
        barmode='stack',
        title="Sentiment across all brands",
        color_discrete_map={
            'Positive': '#2ecc71',
            'Negative': '#e74c3c',
            'Neutral' : '#95a5a6'})
    st.plotly_chart(fig2, use_container_width=True)

st.divider()

# ── Live sentiment predictor ──────────────────
st.subheader("🔮 Live sentiment predictor")
user_text = st.text_area(
    "Type any text to analyse its sentiment:",
    placeholder="e.g. The new iPhone is incredible!")

if user_text:
    stop = set(stopwords.words('english'))
    lem  = WordNetLemmatizer()

    clean = re.sub(r'http\S+|@\w+|#\w+|[^a-z\s]', '',
                   user_text.lower())
    clean = ' '.join([lem.lemmatize(w) for w in clean.split()
                         if w not in stop])

    vec    = tfidf.transform([clean])
    pred   = model.predict(vec)[0]
    proba  = model.predict_proba(vec)[0]
    polarity = TextBlob(user_text).sentiment.polarity

    r1, r2, r3 = st.columns(3)
    r1.metric("ML prediction", pred)
    r2.metric("TextBlob polarity", f"{polarity:+.2f}")
    r3.metric("Model confidence",
               f"{max(proba):.1%}")

# ── Raw data explorer ─────────────────────────
with st.expander("View raw data sample"):
    st.dataframe(filtered[['entity', 'sentiment', 'text']]
                 .sample(min(200, len(filtered))))