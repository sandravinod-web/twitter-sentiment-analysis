# Twitter Sentiment Analysis

Classifies tweets as Positive, Negative or Neutral, with a Streamlit app.

**Tools:** Python, Pandas, NLTK, TF-IDF, scikit-learn, Streamlit, Plotly

## Screenshots

![Dashboard](images/dashboard.png)

![Prediction result](images/result.png)

## Method
- Cleaned and stemmed tweets, keeping negation words.
- Removed validation tweet IDs from training to prevent data leakage.
- Compared five models with GridSearchCV and GroupKFold.
- Selected Logistic Regression by cross-validation macro F1.

## Results (824 unseen tweets, Logistic Regression)
- Accuracy: 0.70
- Macro F1: 0.69
- With leakage the accuracy appears to be 0.92, which is misleading.

## App features
- Dashboard with a brand filter, sentiment summary and charts.
- Tweet analyser showing the predicted sentiment and model scores.

## Limitations
- Works with English text only.
- Can misread sarcasm.
- Predicts the sentiment of the whole tweet, not of a specific brand in it.
- The test set is small (824 tweets).

## Dataset
[Twitter Entity Sentiment Analysis](https://www.kaggle.com/datasets/jp797498e/twitter-entity-sentiment-analysis) on Kaggle.

## How to run
1. `pip install pandas numpy matplotlib seaborn scikit-learn nltk joblib streamlit plotly jupyter`
2. Put the two CSV files from the dataset in this folder.
3. Run all cells in `twitter_sentiment.ipynb`.
4. `streamlit run app.py`
