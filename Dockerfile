FROM python:3.11-slim

# System deps needed by hmmlearn, arch, scipy
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ gfortran libopenblas-dev liblapack-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first (cached layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source
COPY . .

# Create data directories
RUN mkdir -p data/backups logs/reports models data_cache

# Non-root user for security
RUN useradd -m -u 1000 quantbot && chown -R quantbot:quantbot /app
USER quantbot

# Health check — confirms process is alive
HEALTHCHECK --interval=60s --timeout=10s --start-period=120s --retries=3 \
    CMD python -c "from pathlib import Path; import sys; \
        f=Path('data/quantbot.lock'); \
        sys.exit(0 if f.exists() else 1)"

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

ENTRYPOINT ["python", "run.py"]
CMD ["--mode", "paper", "--no-check"]
