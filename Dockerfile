FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY templates/ ./templates/
COPY app.py run_all_experiments.py train_on_custom_dataset.py model_pipeline.joblib ./
COPY multi_source_phishing_dataset.csv sample_modern_phishing_dataset.csv openphish_feed.txt ./

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]
