"""Две модели для Triton: 1) логистическая регрессия, 2) небольшая нейросеть.

Текст превращается в вектор через HashingVectorizer: у него нет словаря,
поэтому Serving считает вектор сам, без дополнительных файлов.
"""
from pathlib import Path

from clearml import Dataset, OutputModel, Task

PROJECT = "Amazon reviews demo"
task = Task.init(project_name=PROJECT, task_name="Sentiment ONNX", output_uri=True)

import onnx
import polars as pl
from skl2onnx import to_onnx
from skl2onnx.common.data_types import FloatTensorType
from skl2onnx.helpers.onnx_helper import select_model_inputs_outputs
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier

args = task.connect({"dataset_version": "1.1", "hidden": 32, "epochs": 4})
FEATURES = 4096  # то же число указано в serving/triton_preprocess.py
folder = Path(Dataset.get(
    dataset_project=PROJECT, dataset_name="Amazon reviews demo dataset",
    dataset_version=f"{args['dataset_version']}.1").get_local_copy())
train, test = pl.read_csv(folder / "raw_train.csv"), pl.read_csv(folder / "raw_test.csv")
vec = HashingVectorizer(n_features=FEATURES, alternate_sign=False, stop_words=None)
x, xt = vec.transform(train["Review"]), vec.transform(test["Review"])
y, yt = train["Polarity"].to_list(), test["Polarity"].to_list()

models = {
    1: LogisticRegression(max_iter=1000, C=10),
    2: MLPClassifier((int(args["hidden"]),), max_iter=int(args["epochs"]), random_state=42),
}
for version, model in models.items():
    model.fit(x, y)
    acc = accuracy_score(yt, model.predict(xt))
    task.get_logger().report_single_value(f"accuracy v{version}", acc)
    graph = to_onnx(
        model, initial_types=[("input", FloatTensorType([None, FEATURES]))],
        options={"zipmap": False}, target_opset={"": 15, "ai.onnx.ml": 2})
    graph = select_model_inputs_outputs(graph, outputs=["probabilities"])
    del graph.graph.output[:]  # после выбора одного выхода тип надо задать заново
    graph.graph.output.append(onnx.helper.make_tensor_value_info(
        "probabilities", onnx.TensorProto.FLOAT, [None, 2]))
    graph.ir_version = 8  # Triton 22.08 не читает более новый формат
    onnx.checker.check_model(graph)
    # Triton ищет файл model.onnx, поэтому модель загружается папкой
    folder_out = Path(f"onnx_v{version}")
    folder_out.mkdir(exist_ok=True)
    (folder_out / "model.onnx").write_bytes(graph.SerializeToString())
    out = OutputModel(task=task, name=f"sentiment-triton-v{version}", framework="ONNX")
    out.update_weights_package(weights_path=str(folder_out), auto_delete_file=False)
    print(f"v{version}: accuracy={acc:.3f} model_id={out.id}")
