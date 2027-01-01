FROM python:3.12-slim

# Debian installs the engine to /usr/games, which is not on PATH.
RUN apt-get update \
    && apt-get install -y --no-install-recommends stockfish \
    && rm -rf /var/lib/apt/lists/*
# Two engines unless told otherwise: in a container the processor count is the whole
# machine's, so the app's own guess would start dozens on a shared host.
ENV STOCKFISH_PATH=/usr/games/stockfish \
    STOCKFISH_WORKERS=2 \
    PYTHONUNBUFFERED=1

WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app

RUN useradd --create-home appuser && mkdir data && chown appuser data
USER appuser

EXPOSE 8000
# Hosts that assign a port pass it in as PORT. The short shutdown leaves time to hand
# the analysis line over before the host kills the process.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --timeout-graceful-shutdown 5"]
