FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src \
    MLFLOW_DISABLE_TELEMETRY=true MODEL_PATH=/app/artifacts/model.joblib
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
# Train at build time so the image ships with a model; mount a volume over /app/artifacts to swap models.
RUN python -m fad.train --quick

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "fad.api:app", "--host", "0.0.0.0", "--port", "8000"]
