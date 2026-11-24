# Alfaz: web page + prediction server in one small container (CPU only).
FROM python:3.11-slim

# Hugging Face Spaces runs containers as user 1000
RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend backend
COPY web web

# listen on all interfaces, on the port the host expects
ENV HOST=0.0.0.0 PORT=7860 PYTHONUNBUFFERED=1
USER user
EXPOSE 7860
CMD ["python", "backend/server.py"]
