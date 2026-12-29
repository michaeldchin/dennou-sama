FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# ffmpeg transcodes TTS PCM for Discord voice; libopus0 encodes it and decodes
# received voice audio.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libopus0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY bot/ bot/
COPY config/ config/

# The runtime user is non-root; make the code readable/traversable regardless of
# the permissions the build-context files happened to have on the host.
RUN chmod -R a+rX /app/bot /app/config

# Writable data dir for the SQLite DB, backups and heartbeat.
RUN useradd --create-home --uid 1000 botuser \
    && mkdir -p /app/data && chown -R botuser:botuser /app/data /app/config
USER botuser

CMD ["python", "-m", "bot"]
