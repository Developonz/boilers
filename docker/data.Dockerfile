FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app/backend:/app/training
WORKDIR /app
RUN pip install --no-cache-dir fastapi==0.115.12 uvicorn==0.34.0 pandas==2.3.3 numpy==2.2.6 tzdata pyarrow "httpx>=0.25,<1" "python-dotenv>=1,<2" "psycopg[binary,pool]>=3.2,<4" "openpyxl>=3.1,<4"
COPY backend/jobs/__init__.py backend/jobs/profiling.py ./backend/jobs/
COPY backend/storage ./backend/storage
COPY backend/telemetry ./backend/telemetry
COPY backend/model_packages ./backend/model_packages
COPY backend/risk/__init__.py backend/risk/classifier.py backend/risk/artifacts.py backend/risk/preparation.py ./backend/risk/
COPY backend/migrations ./backend/migrations
COPY backend/data_service.py backend/import_monitoring_data.py ./backend/
COPY training/data_tools/__init__.py training/data_tools/opc_hourly.py ./training/data_tools/
USER 65532:65532
CMD ["uvicorn", "data_service:app", "--host", "0.0.0.0", "--port", "8002"]
