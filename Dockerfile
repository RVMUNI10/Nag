# Container for Google Cloud Run (also works on Fly.io or any Docker host)
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py .

# Cloud Run sets $PORT (8080). One process, 4 threads: Cloud Run gives 1 CPU.
CMD exec gunicorn --bind :$PORT -w 1 --threads 4 --timeout 0 main:app
