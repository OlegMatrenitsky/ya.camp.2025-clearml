"""Текст -> вектор для Triton, вероятности -> ответ."""
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

LABELS = ("negative", "positive")


class Preprocess(object):
    def __init__(self):
        self.vec = HashingVectorizer(n_features=4096, alternate_sign=False, stop_words=None)

    def preprocess(self, body, state, collect_custom_statistics_fn=None):
        state["truth"] = body.get("truth")
        return self.vec.transform([body["text"]]).toarray().astype(np.float32)

    def postprocess(self, data, state, collect_custom_statistics_fn=None):
        probs = np.asarray(data).reshape(-1)
        label = LABELS[int(probs.argmax())]
        stats = {"label": label}
        if state["truth"]:
            stats["correct"] = "yes" if state["truth"] == label else "no"
        if collect_custom_statistics_fn:
            collect_custom_statistics_fn(stats)
        return {"label": label, "confidence": round(float(probs.max()), 4)}
