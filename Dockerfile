FROM python:3.12-slim
WORKDIR /srv
# CPU-only torch keeps the image much smaller
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# bake the embedding model into the image so startup does not download it
ENV HF_HOME=/srv/hf
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
COPY app ./app
COPY data/catalog.json data/catalog.json
COPY data/ml-latest-small data/ml-latest-small
# LM Studio running on the host machine; override with -e for another provider
ENV ANTHROPIC_BASE_URL=http://host.docker.internal:1234 \
    ANTHROPIC_API_KEY=lmstudio \
    AGENT_MODEL=qwen/qwen3-8b
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
