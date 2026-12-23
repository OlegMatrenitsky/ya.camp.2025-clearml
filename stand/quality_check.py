"""Отправляет размеченные отзывы в модель, чтобы точность попала в Prometheus.

Использование: python quality_check.py [endpoint] [число запросов]
"""
import csv
import json
import os
import random
import sys
import urllib.request
from pathlib import Path

endpoint = sys.argv[1] if len(sys.argv) > 1 else "sentiment"
count = int(sys.argv[2]) if len(sys.argv) > 2 else 50
url = os.environ.get("SERVING_URL", "http://127.0.0.1:8082/serve") + "/" + endpoint
# batch_2 не участвует в обучении на версии 1.1
path = Path(__file__).resolve().parent.parent / "mlops-example/data/raw/batch_2.csv"
with open(path, newline="", encoding="utf-8") as f:
    rows = random.sample(list(csv.DictReader(f)), count)
ok = 0
for row in rows:
    truth = "positive" if row["Polarity"] == "2" else "negative"
    req = urllib.request.Request(
        url, json.dumps({"text": row["Review"], "truth": truth}).encode(),
        {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        ok += json.load(r)["label"] == truth
print(f"{endpoint}: {ok}/{count} верно")
