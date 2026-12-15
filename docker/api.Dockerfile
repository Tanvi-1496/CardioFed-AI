FROM python:3.13-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
# CPU build of PyTorch: the CUDA build would add several gigabytes.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY cardiofed cardiofed
COPY backend backend
COPY configs configs
RUN useradd --create-home --uid 1000 app && mkdir -p data artifacts && chown app data artifacts
USER app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=40s CMD \
    ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/api/health')"]
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
