FROM python:3.11.9-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Default: run the full benchmark (about 30-40 s) on sample evaluation data.
CMD ["python", "-m", "mm.benchmark", "--seeds", "10", "--steps", "5000", "--out", "results"]
