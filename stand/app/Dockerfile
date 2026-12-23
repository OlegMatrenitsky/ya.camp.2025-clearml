FROM python:3.11.13-slim-bookworm
RUN pip install --no-cache-dir "streamlit>=1.40,<2" requests
WORKDIR /app
COPY app.py .
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--browser.gatherUsageStats=false"]
