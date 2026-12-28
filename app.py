import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
from text_utils import clean_text

st.set_page_config(page_title='Tweet Sentiment App', page_icon='💬', layout='wide')
colors = {'Positive': '#54a24b', 'Neutral': '#9d9d9d', 'Negative': '#e45756'}


@st.cache_resource
def load_model():
    return joblib.load('sentiment_model.pkl')


@st.cache_data
def load_data():
    df = pd.read_csv('twitter_training.csv', names=['Id', 'Media', 'Target', 'Text'])
    return df[df.Target.isin(colors)].dropna(subset=['Text'])


def dashboard():
    st.subheader('📊 Tweet Sentiment Dashboard')
    st.caption('Logistic Regression on unseen tweets: accuracy 70%, macro F1 0.69')
    df = load_data()
    brands = st.multiselect('Brand or topic (all if empty)', sorted(df.Media.unique()))
    view = df[df.Media.isin(brands)] if brands else df
    share = view.Target.value_counts(normalize=True) * 100
    boxes = st.columns(4)
    boxes[0].metric('Tweets', f'{len(view):,}', border=True)
    for box, label in zip(boxes[1:], colors):
        box.metric(label, f'{share.get(label, 0):.1f}%', border=True)
    left, right = st.columns([1, 2])
    pie = px.pie(view, names='Target', hole=0.6, color='Target', color_discrete_map=colors)
    pie.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0))
    left.plotly_chart(pie)
    # show only the 10 most discussed brands so the names stay readable
    top_brands = view.Media.value_counts().head(10).index
    top = (view[view.Media.isin(top_brands)].groupby(['Media', 'Target'])
           .size().reset_index(name='Tweets'))
    bar = px.bar(top, x='Media', y='Tweets', color='Target', color_discrete_map=colors)
    bar.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0), xaxis_title=None)
    right.plotly_chart(bar)


@st.dialog('Result', width='large')
def show_result(text):
    model = load_model()
    cleaned = clean_text(text)
    # no known word means the model has nothing to judge
    if model.named_steps['tfidf'].transform([cleaned]).nnz == 0:
        st.warning('No known words found. Try a longer English sentence.')
        return
    scores = pd.Series(model.predict_proba([cleaned])[0], index=model.classes_)
    result = scores.idxmax()
    show = {'Positive': st.success, 'Neutral': st.info, 'Negative': st.error}[result]
    show(f'{result} (model score {scores.max():.0%})')
    fig = px.bar(x=scores.index, y=scores.values * 100, color=scores.index,
                 color_discrete_map=colors)
    fig.update_layout(height=260, showlegend=False, xaxis_title=None, yaxis_title='Score %')
    st.plotly_chart(fig)


def analyse():
    st.subheader('🔍 Analyse a Tweet')
    text = st.text_area('Type an English tweet', 'I love this game, the new update is amazing!')
    if st.button('Analyse', type='primary'):
        show_result(text)


page = st.navigation([st.Page(dashboard, title='Dashboard', icon='📊', default=True),
                      st.Page(analyse, title='Analyse Tweet', icon='🔍')])
page.run()