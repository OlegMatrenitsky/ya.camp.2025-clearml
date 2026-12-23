"""Обработка запроса для sklearn-модели: та же очистка текста, что в пайплайне."""
import re

import nltk

nltk.download("stopwords")
nltk.download("wordnet")
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

LABELS = {1: "negative", 2: "positive"}


class Preprocess(object):
    def __init__(self):
        self.stop = set(stopwords.words("english"))
        self.lemmatizer = WordNetLemmatizer()
        self.lemmatizer.lemmatize("warmup")  # словарь грузится лениво

    def clean(self, text):
        text = re.sub(
            r"https?://\S+|www\.\S+|\[.*?\]|[^a-zA-Z\s]+|\w*\d\w*", "", text.lower())
        text = re.sub(r"[^a-z]+", " ", text)
        return " ".join(
            self.lemmatizer.lemmatize(w) for w in text.split() if w not in self.stop)

    def preprocess(self, body, state, collect_custom_statistics_fn=None):
        state["truth"] = body.get("truth")
        return [self.clean(body["text"])]

    def postprocess(self, data, state, collect_custom_statistics_fn=None):
        label = LABELS[int(data[0])]
        stats = {"label": label}
        if state["truth"]:
            stats["correct"] = "yes" if state["truth"] == label else "no"
        if collect_custom_statistics_fn:
            collect_custom_statistics_fn(stats)
        return {"label": label}
