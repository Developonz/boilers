FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app/backend:/app/backend/ml_service
WORKDIR /app/backend
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 tzdata && rm -rf /var/lib/apt/lists/*
COPY backend/ml_service/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY backend/shared ./shared
COPY backend/ml_service ./ml_service
CMD ["uvicorn", "ml_service.app:app", "--host", "0.0.0.0", "--port", "8001", "--workers", "1"]
