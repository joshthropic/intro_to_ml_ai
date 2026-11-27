FROM python:3.14-slim

# Add uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv

WORKDIR /app
ENV UV_PYTHON_DOWNLOADS=0

# Install dependencies first so Docker can cache them
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

# Copy the app and model
COPY api_build ./api_build
COPY spam_model.joblib ./

# Don't run the app as root
RUN useradd --create-home appuser
USER appuser

ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000

CMD ["sh", "-c", "exec uvicorn api_build.main:app --host 0.0.0.0 --port ${PORT:-8000}"]