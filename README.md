# YouTube 影片音訊轉文字網站（部署版）

本專案使用 **FastAPI + youtube-transcript-api + yt-dlp + faster-whisper**，支援先抓現成字幕，無字幕時自動下載音訊進行 AI 語音辨識，並提供繁體中文轉換、時間軸切換、一鍵複製與 `.TXT` / `.SRT` / `.MD` 下載。

## 目錄結構

```text
deploy/
├── app.py              # FastAPI 後端與非同步轉錄任務排程
├── static/
│   └── index.html      # 前端網頁介面（直接呼叫 /api/transcribe 與 /api/jobs/{job_id}）
├── requirements.txt    # Python 依賴套件
├── Dockerfile          # 已內建 ffmpeg 與預下載 Whisper 模型
└── README.md           # 部署說明
```

## 快速部署方式

### 方式一：Render / Railway / Zeabur（推薦）
1. 將 `deploy/` 內的所有檔案推送到 GitHub 儲存庫根目錄（或設定 Root Directory 為 `deploy`）。
2. 在雲端平台選擇 **Docker** 部署方式（自動讀取 `Dockerfile`）。
3. 服務埠號設為 `8000`（`Dockerfile` 與 `app.py` 皆已設定監聽 `0.0.0.0:8000`）。
4. 建議記憶體規格選擇 **至少 1GB～2GB RAM**（供 `faster-whisper` 執行推論）。

### 方式二：自有 VPS / Docker 本機執行
```bash
docker build -t youtube-transcriber .
docker run -d -p 8000:8000 --name yt-transcriber youtube-transcriber
```
啟動後開啟 `http://localhost:8000` 即可使用。

## 選用環境變數
- `WHISPER_MODEL`：預設 `base`（可依機器記憶體調整為 `tiny` 或 `small`）。
- `YTDLP_COOKIES_FILE`：若雲端主機 IP 遭 YouTube 限制下載音訊，可掛載 Netscape 格式 `cookies.txt` 路徑。
