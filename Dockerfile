FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY bot/ bot/
COPY config/ config/

# Writable data dir for the SQLite DB, backups and heartbeat.
RUN useradd --create-home --uid 1000 botuser \
    && mkdir -p /app/data && chown -R botuser:botuser /app/data /app/config
USER botuser

CMD ["python", "-m", "bot"]
