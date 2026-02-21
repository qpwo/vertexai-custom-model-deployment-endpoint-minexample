FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime
WORKDIR /app
RUN pip install --no-cache-dir fastapi uvicorn
COPY weights/ ./weights/
COPY serve.py .
CMD ["python", "serve.py"]
