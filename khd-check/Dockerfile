FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir "psycopg[binary]>=3.2,<4" tzdata
COPY check.py .
USER 65532:65532
ENTRYPOINT ["python", "-B", "check.py"]
