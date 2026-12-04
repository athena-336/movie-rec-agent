FROM python:3.12-slim
WORKDIR /srv
ENV HF_HOME=/opt/hf PYTHONUNBUFFERED=1

# CPU-only torch: the default Linux x86 wheel pulls several GB of CUDA libraries
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY data ./data
# download the embedding model and build the embeddings once, at build time
RUN python -c "from app.catalog import MovieCatalog; MovieCatalog()"
ENV HF_HUB_OFFLINE=1

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
