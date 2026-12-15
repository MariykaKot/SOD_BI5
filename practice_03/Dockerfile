FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

COPY src/clean.py ./src/clean.py

# Данные и секреты в образ не копируются. ./data монтируется при запуске.
CMD ["python", "src/clean.py"]
