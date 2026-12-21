FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app/backend
WORKDIR /app/backend
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 tzdata && rm -rf /var/lib/apt/lists/*
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt "matplotlib>=3.8"
COPY backend/auth ./auth
COPY backend/dashboard ./dashboard
COPY backend/jobs ./jobs
COPY backend/migrations ./migrations
COPY backend/model_packages ./model_packages
COPY backend/regression ./regression
COPY backend/risk ./risk
COPY backend/storage ./storage
COPY backend/telemetry ./telemetry
COPY backend/ml_service.py .
COPY backend/lib ./lib
COPY backend/data_tools/__init__.py backend/data_tools/opc_repair_labels.py backend/data_tools/repair_schema.py /app/backend/data_tools/
CMD ["uvicorn", "ml_service:app", "--host", "0.0.0.0", "--port", "8001", "--workers", "1"]
