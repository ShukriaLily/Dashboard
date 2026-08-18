# Dockerfile for Predictive Bridge Maintenance System
# Provides reproducible execution environment with all dependencies

FROM python:3.10-slim

# Install system dependencies (libgomp1 required for LightGBM)
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy pyproject.toml first for layer caching
COPY pyproject.toml .

# Install package in editable mode with dev dependencies
RUN pip install --no-cache-dir -e .[dev]

# Copy the rest of the project
COPY . .

# Expose Streamlit default port
EXPOSE 8501

# Run the Streamlit dashboard
CMD ["streamlit", "run", "src/dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
