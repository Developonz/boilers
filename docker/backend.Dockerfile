FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app/backend
RUN pip install --no-cache-dir fastapi==0.115.12 uvicorn==0.34.0 "httpx>=0.25,<1" "pydantic-settings>=2,<3" "python-dotenv>=1,<2" pandas==2.3.3 "psycopg[binary,pool]>=3.2,<4" tzdata
COPY backend/auth ./auth
COPY backend/dashboard/__init__.py backend/dashboard/auth_routes.py backend/dashboard/export_routes.py backend/dashboard/review_routes.py ./dashboard/
COPY backend/storage ./storage
COPY backend/jobs/__init__.py backend/jobs/profiling.py ./jobs/
COPY backend/gateway.py .
USER 65532:65532
CMD ["uvicorn", "gateway:app", "--host", "0.0.0.0", "--port", "8000"]
