FROM python:3.12-slim

WORKDIR /app

# System deps for PyTorch / PyG
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY halbs/ halbs/
COPY checkpoints/ checkpoints/

EXPOSE 8080 8081

ENTRYPOINT ["python", "-m", "halbs.main"]
