FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
COPY src ./src

RUN pip install --no-cache-dir .

EXPOSE 18080

CMD ["python", "-m", "gateway", "--config", "/app/config.toml", "--host", "0.0.0.0", "--port", "18080"]
