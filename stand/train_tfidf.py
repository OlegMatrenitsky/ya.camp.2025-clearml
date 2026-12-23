"""TF-IDF + BernoulliNB: параметры, метрики, примеры ответов и модель в ClearML."""
from pathlib import Path

from clearml import Dataset, OutputModel, Task

Task.add_requirements("scikit-learn", "1.2.2")  # как в образе Serving
Task.add_requirements("numpy", "1.26.4")
Task.add_requirements("pyarrow", "20.0.0")  # нужен polars для to_pandas
Task.add_requirements("pandas", "2.3.0")  # нужен для таблиц в ClearML
PROJECT = "Amazon reviews demo"
MODEL = "TF-IDF Vectorize BernoulliNB"
task = Task.init(project_name=PROJECT, task_name=MODEL, output_uri=True)
task.set_base_docker("python:3.11.13-slim-bookworm")

import joblib
import polars as pl
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.naive_bayes import BernoulliNB
from sklearn.pipeline import Pipeline

args = {
    "dataset_name": "Amazon reviews demo dataset",
    "dataset_version": "1.1",
    "max_features": 1000,
    "ngram_max": 1,
    "alpha": 1.0,
}
args = task.connect(args)
log = task.get_logger()


def load(postfix, name):
    ds = Dataset.get(
        dataset_project=PROJECT, dataset_name=args["dataset_name"],
        dataset_version=f"{args['dataset_version']}.{postfix}",
    )
    return pl.read_parquet(
        Path(ds.get_local_copy()) / f"processed_{name}.parquet"
    ).with_columns(pl.col("corpus").list.join(" "))


train, test = load(2, "train"), load(3, "test")
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=int(args["max_features"]), ngram_range=(1, int(args["ngram_max"])))),
    ("bernoulli", BernoulliNB(alpha=float(args["alpha"]))),
])
model.fit(train["corpus"].to_list(), train["Polarity"].to_list())
truth = test["Polarity"].to_list()
pred = model.predict(test["corpus"].to_list())

log.report_single_value("accuracy", accuracy_score(truth, pred))
log.report_single_value("f1", f1_score(truth, pred, pos_label=2))
log.report_confusion_matrix(
    "Confusion matrix", "test", confusion_matrix(truth, pred, labels=[1, 2]),
    xaxis="predicted", yaxis="true",
    xlabels=["negative", "positive"], ylabels=["negative", "positive"])
samples = test.select("Review", "Polarity").with_columns(pl.Series("predicted", pred))
log.report_table("Samples", "test", table_plot=samples.head(20).to_pandas())
log.report_table(
    "Samples", "errors",
    table_plot=samples.filter(pl.col("Polarity") != pl.col("predicted")).head(20).to_pandas())

joblib.dump(model, "model.pkl", compress=True)
out = OutputModel(task=task, name=MODEL, framework="scikit-learn")
out.update_weights("model.pkl", auto_delete_file=False)
print("accuracy", accuracy_score(truth, pred), "model id", out.id)
