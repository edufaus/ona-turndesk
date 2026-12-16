FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 git \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
    torch==2.7.1+cpu \
    && pip install --no-cache-dir \
    "numpy<2" soundfile scipy "transformers==4.57.6" "huggingface_hub==0.36.2" \
    safetensors fastapi uvicorn python-multipart \
    && pip install --no-cache-dir --no-deps qwen-asr==0.0.6

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH="/home/user/.local/bin:$PATH" PYTHONUNBUFFERED=1

WORKDIR /app
COPY --chown=user . /app

EXPOSE 7860
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
