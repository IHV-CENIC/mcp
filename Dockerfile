# MCP-only container image (no Qdrant)
#
# Use this image when running Qdrant separately (e.g., on Kubernetes).

# Python stays on 3.14: onnxruntime 1.32.0, which fastembed needs, has no Python 3.15 wheel.
FROM python:3.14.7-slim-trixie@sha256:ce40764625a4ff50df3548277632e7f96c4e77fe75fa848aae9885476e7df5a4

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src:/app

# Keep Hugging Face/fastembed caches inside the image filesystem.
ENV HF_HOME=/app/.cache/huggingface

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
    ca-certificates \
    libgomp1 \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt \
    && pip check

COPY src ./src
COPY scripts ./scripts
COPY common/ ./common/

# Prefetch the default embedding model during build so runtime does not need
# outbound access to Hugging Face.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding(model_name='BAAI/bge-base-en-v1.5')"

EXPOSE 9291

ENV MCP_HOST=0.0.0.0 \
    MCP_PORT=9291

CMD ["python", "-m", "ihv.mcp_server"]
