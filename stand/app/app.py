import os

import requests
import streamlit as st

URL = os.environ.get("SERVING_URL", "http://127.0.0.1:8082/serve")
st.title("Тональность отзыва")
endpoint = st.text_input("Endpoint", "sentiment_analyze/1")
text = st.text_area("Отзыв на английском", "Great book, I loved every page of it.")
if st.button("Проверить") and text.strip():
    try:
        r = requests.post(f"{URL}/{endpoint}", json={"text": text}, timeout=30)
        r.raise_for_status()
        answer = r.json()
        good = answer["label"] == "positive"
        (st.success if good else st.error)("Положительный" if good else "Отрицательный")
        st.json(answer)
    except requests.RequestException as e:
        st.warning(f"Модель не ответила: {e}")
