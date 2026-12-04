# Pinned base image + fully pinned test toolchain. Runtime is stdlib-only.
FROM python:3.12.7-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 PYTHONPATH=/app/src
WORKDIR /app
COPY requirements-dev.lock .
RUN pip install --no-cache-dir --no-deps -r requirements-dev.lock
COPY config ./config
COPY data ./data
COPY src ./src
COPY tests ./tests
COPY pyproject.toml .
ENTRYPOINT ["python", "-m", "voiceguard"]
CMD ["pipeline", "--calls", "3000", "--workers", "4", "--out", "/app/out"]
