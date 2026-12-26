FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY data ./data
COPY core ./core
COPY app ./app

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

# The app only reads its own files; yfinance keeps a small cache in the home folder.
RUN useradd --uid 1000 --create-home app
USER app

EXPOSE 8050
# One worker, so all visitors share the same price cache.
CMD ["gunicorn", "app.dashboard:server", "--bind", "0.0.0.0:8050", "--workers", "1", "--threads", "4", "--timeout", "120", "--worker-tmp-dir", "/dev/shm"]
