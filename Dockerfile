FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.16 /uv /uvx /bin/

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./

COPY src/ ./src/

RUN uv sync --locked --no-dev

ENV PATH="/app/.venv/bin:$PATH" 

ENV CHURN_MODEL_PATH=/app/models/churn_random_forest.joblib

EXPOSE 8000

CMD ["uvicorn", "customer_churn_ml.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
    