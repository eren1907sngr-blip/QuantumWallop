# QuantumWallop scoring server (chat UI + CSV scoring + REST API) for on-prem or private-cloud pilots.
#
#   docker run -p 7860:7860 ghcr.io/eren1907sngr-blip/quantumwallop:latest
#   docker run -p 7860:7860 -e API_KEY=change-me -v $PWD/model.pt:/models/model.pt \
#              -e QW_CHECKPOINT=/models/model.pt -e HF_REPO_ID_BITCOIN=none ghcr.io/eren1907sngr-blip/quantumwallop
#
# By default the models are downloaded from Hugging Face at startup. For an air-gapped pilot, mount
# a checkpoint and set QW_CHECKPOINT (and HF_REPO_ID_BITCOIN=none); nothing then leaves the machine.
# Research demo, not financial advice.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    PORT=7860 GRADIO_ANALYTICS_ENABLED=False HF_HOME=/home/app/.cache/huggingface

RUN useradd --create-home app
WORKDIR /app

COPY requirements-app.txt .
RUN pip install -r requirements-app.txt

COPY src/ src/
COPY assets/ assets/
COPY app.py config.yaml LICENSE THIRD_PARTY_NOTICES.md ./

USER app
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=10s --start-period=180s \
    CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/api/health')"
CMD ["python", "app.py"]
