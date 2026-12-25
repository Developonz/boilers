FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app/backend
WORKDIR /app/backend
COPY backend/data_service/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY backend/shared/__init__.py backend/shared/profiling.py backend/shared/classifier_config.py ./shared/
COPY backend/shared/storage ./shared/storage
COPY backend/shared/migrations ./shared/migrations
COPY backend/shared/telemetry ./shared/telemetry
COPY backend/data_service ./data_service
COPY diagnostics/*.py ./diagnostics/
WORKDIR /app
USER 65532:65532
CMD ["uvicorn", "data_service.app:app", "--host", "0.0.0.0", "--port", "8002", "--workers", "1"]
