# MCP-only container image (no Qdrant)
#
# Use this image when running Qdrant separately (e.g., on Kubernetes).

FROM python:3.12.14-slim-trixie

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/mcp/src

# Keep Hugging Face/fastembed caches inside the image filesystem.
ENV HF_HOME=/app/.cache/huggingface

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
    ca-certificates \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt \
    && pip check

COPY mcp/src ./mcp/src
COPY mcp/scripts ./mcp/scripts

# Prefetch the default embedding model during build so runtime does not need
# outbound access to Hugging Face.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding(model_name='BAAI/bge-base-en-v1.5')"

EXPOSE 9291

ENV MCP_HOST=0.0.0.0 \
    MCP_PORT=9291

CMD ["python", "-m", "ihv.mcp_server"]
