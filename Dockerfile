FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    libopenslide0 \
    openslide-tools \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY nebulae_nephrons /app/nebulae_nephrons
COPY tests /app/tests

ENTRYPOINT ["python", "-m", "nebulae_nephrons.pipeline"]
CMD ["--input", "/data/kpmp_open", "--output", "/output", "--seed", "42"]
