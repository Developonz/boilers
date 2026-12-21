FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app/backend
COPY backend/api/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY backend/shared/__init__.py backend/shared/profiling.py ./shared/
COPY backend/shared/classifier_config.py ./shared/
COPY backend/shared/telemetry/__init__.py backend/shared/telemetry/mechanism_states.py ./shared/telemetry/
COPY backend/shared/storage ./shared/storage
COPY backend/shared/auth ./shared/auth
COPY backend/api ./api
USER 65532:65532
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
