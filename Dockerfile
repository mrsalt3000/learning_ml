FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=300 \
    MPLBACKEND=Agg

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgomp1 \
        libfreetype6 \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN python -m pip install --no-cache-dir --prefer-binary --retries 10 --timeout 300 -r requirements.txt

# Ноутбуки ссылаются на это имя ядра; регистрируем его в системном prefix.
RUN python -m ipykernel install --sys-prefix \
    --name learning-ml \
    --display-name "Python (learning_ml)"

COPY . .

RUN useradd --create-home --uid 1000 app \
    && mkdir -p /data /app/artifacts \
    && chown -R app:app /app /data

USER app

EXPOSE 8091 8890

CMD ["python", "-m", "uvicorn", "portal.app:app", "--host", "0.0.0.0", "--port", "8091"]
