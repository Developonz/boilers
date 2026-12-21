FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY database.py planner.py workbook.py sync.py report.py rollback.py ./
USER 65532:65532
ENTRYPOINT ["python", "sync.py"]
CMD ["plan"]
