FROM python:3.13-slim-bookworm

WORKDIR /mailguard/

RUN pip install --no-cache-dir uv

COPY  pyproject.toml uv.lock ./

RUN uv sync --frozen --no-dev

COPY ./app ./app
COPY ./artifacts/vectorizer.joblib ./artifacts/vectorizer.joblib

EXPOSE 8000

CMD ["uv", "run", "uvicorn", "app.app:app", "--host", "0.0.0.0", "--port", "8000"]
