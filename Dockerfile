# Web app: React + FastAPI + the models. See run_app.sh.
#
#   docker build -t retouche-image .                                CPU (default)
#   docker build -t retouche-image:gpu --build-arg TORCH=cu132 .    NVIDIA GPU

# Stage 1: Build React
FROM node:22-alpine AS frontend-builder

WORKDIR /app/frontend

COPY frontend/package*.json ./
RUN npm ci

COPY frontend/ ./
RUN npm run build


# Stage 2: Install the Python packages and download the weights
FROM python:3.11-slim AS python-builder

# Needed by pip to install MobileSAM, not needed to run the app
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

COPY backend/requirements.txt backend/requirements.txt
COPY ml/requirements-app.txt ml/requirements-app.txt

# "cpu", or a CUDA version that exists for this torch: cu132, cu134
ARG TORCH=cpu
# The cache keeps the finished downloads if the build stops: it is not in the image.
ENV PIP_DEFAULT_TIMEOUT=60 PIP_RETRIES=10 PIP_DISABLE_PIP_VERSION_CHECK=1
# torch comes first, from its own site: the PyPI version always brings the GPU files
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install \
        --index-url "https://download.pytorch.org/whl/${TORCH}" \
        --extra-index-url https://pypi.org/simple \
        $(grep -E '^torch(vision)?==' ml/requirements-app.txt | sed "s/$/+${TORCH}/")
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r backend/requirements.txt -r ml/requirements-app.txt

# The weights are part of the image: nothing is downloaded when the app starts.
# load() also opens them, so a bad file stops the build.
COPY ml/segmentation/inference/ ml/segmentation/inference/
COPY ml/retouching/inference/ ml/retouching/inference/
ENV HOME=/home/app
RUN python -c "\
from ml.segmentation.inference.segmenters import MobileSAMSegmenter; \
from ml.retouching.inference.inpainters import LaMaInpainter; \
MobileSAMSegmenter().load(); \
LaMaInpainter().load()"


# Stage 3: Run FastAPI + React
FROM python:3.11-slim

RUN useradd --create-home --uid 1000 app

COPY --from=python-builder /opt/venv /opt/venv
COPY --from=python-builder --chown=app:app /home/app/.cache /home/app/.cache

WORKDIR /app

# Only the code that the app uses
COPY backend/app/ backend/app/
COPY ml/common/pipeline.py ml/common/pipeline.py
COPY ml/configs/ ml/configs/
COPY ml/segmentation/inference/ ml/segmentation/inference/
COPY ml/retouching/inference/ ml/retouching/inference/
COPY --from=frontend-builder /app/frontend/dist frontend/dist

ENV PATH=/opt/venv/bin:$PATH \
    HOME=/home/app \
    PYTHONUNBUFFERED=1

USER app

EXPOSE 7860

# One worker: each worker would load its own copy of the models
CMD ["uvicorn", "backend.app.main:app", \
     "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
