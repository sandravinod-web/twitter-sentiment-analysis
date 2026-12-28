import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer
from nltk.tokenize import TweetTokenizer

nltk.download('stopwords', quiet=True)
tokenizer = TweetTokenizer()
stemmer = SnowballStemmer('english')
# keep negation words: "not good" must stay different from "good"
stop_words = set(stopwords.words('english')) - {'not', 'no', 'nor'}


def clean_text(text):
    text = re.sub(r'http\S+|@\w+', ' ', str(text))
    text = re.sub(r'[^a-zA-Z]', ' ', text).lower()
    words = tokenizer.tokenize(text)
    return ' '.join(stemmer.stem(w) for w in words if len(w) > 1 and w not in stop_words)
