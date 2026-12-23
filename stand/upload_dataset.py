"""Загружает первые три куска train.csv как версии 1.0, 1.1 и 1.2 датасета."""
from pathlib import Path

import polars as pl
from clearml import Dataset

NAME = "Amazon reviews demo dataset"
PROJECT = "Amazon reviews demo"
ROWS, VERSIONS = 25_000, 3

data = Path(__file__).resolve().parent.parent / "mlops-example" / "data"
(data / "raw").mkdir(parents=True, exist_ok=True)
frame = pl.read_csv(
    data / "train.csv",
    has_header=False,
    new_columns=["Polarity", "Title", "Review"],
    n_rows=ROWS * VERSIONS,
).with_row_index().with_columns(pl.col("index") // ROWS)

parent = None
for i in range(VERSIONS):
    batch = frame.filter(pl.col("index") == i)
    path = data / "raw" / f"batch_{i}.csv"
    batch.write_csv(path)
    ds = Dataset.create(
        dataset_name=NAME,
        dataset_project=PROJECT,
        dataset_version=f"1.{i}",
        parent_datasets=[parent] if parent else None,
        description=f"Amazon reviews, строки до {(i + 1) * ROWS}",
    )
    ds.add_files(path=str(path))
    counts = batch.group_by("Polarity").len().sort("Polarity")
    log = ds.get_logger()
    log.report_table("Preview", "head", table_plot=batch.head(5).to_pandas())
    log.report_histogram(
        "Polarity", "count", values=counts["len"].to_list(),
        xlabels=[str(x) for x in counts["Polarity"].to_list()], yaxis="rows",
    )
    ds.upload()
    ds.finalize()
    parent = ds
    print(f"версия 1.{i}: {batch.height} строк, id={ds.id}")
