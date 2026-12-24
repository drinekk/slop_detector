FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt requirements-hf.txt ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir -r requirements-hf.txt

COPY src ./src
COPY web ./web
COPY artifacts ./artifacts

ENV ENABLE_BINOCULARS=1 \
    BINO_OBSERVER=Qwen/Qwen2.5-3B \
    BINO_PERFORMER=Qwen/Qwen2.5-3B-Instruct \
    BINO_MAX_LENGTH=256 \
    BINO_THRESHOLD=0.972 \
    HF_HOME=/tmp/huggingface

EXPOSE 7860

CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "7860"]
