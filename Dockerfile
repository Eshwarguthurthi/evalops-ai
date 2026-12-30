FROM python:3.12-slim
# Optional: extra .crt files for networks where antivirus or a proxy scans HTTPS. See README.
COPY certs/ /usr/local/share/ca-certificates/
RUN update-ca-certificates
ENV SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt PIP_CERT=/etc/ssl/certs/ca-certificates.crt
WORKDIR /srv
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip pip install -r requirements.txt
RUN useradd --create-home app && mkdir -p /data && chown app /data
# Download the embedding model now, so the first question is fast.
RUN python -c "import truststore; truststore.inject_into_ssl(); from fastembed import TextEmbedding; TextEmbedding('sentence-transformers/all-MiniLM-L6-v2', cache_dir='/opt/models')" && chown -R app /opt/models
COPY --chown=app . .
USER app
ENV EMBEDDING_CACHE_DIR=/opt/models MLFLOW_TRACKING_URI=sqlite:////data/mlflow.db
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
