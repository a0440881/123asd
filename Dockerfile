FROM python:3.12-slim

WORKDIR /app

# 安裝 ffmpeg 與基本系統套件，提升音訊解碼與 yt-dlp 相容性
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 預先下載 Whisper 模型權重到映像檔中，避免首次轉錄逾時或記憶體波動
ENV WHISPER_MODEL=base
RUN python3 -c "import os; from faster_whisper import WhisperModel; WhisperModel(os.environ.get('WHISPER_MODEL', 'base'), device='cpu', compute_type='int8')"

COPY app.py .
COPY static/ ./static/

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
