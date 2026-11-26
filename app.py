import os
import re
import shutil
import socket
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

socket.setdefaulttimeout(20)

app = FastAPI(title="YouTube 影片轉文字")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE = Path(__file__).parent

VIDEO_ID_RE = re.compile(r"(?:v=|youtu\.be/|/shorts/|/embed/|/live/)([\w-]{11})")
RAW_ID_RE = re.compile(r"^[\w-]{11}$")

LANG_PREFS = [
    "zh-Hant", "zh-Hant-TW", "zh-TW", "zh-HK", "zh-Hans", "zh-CN",
    "zh", "zh-TW-HK", "yue", "ja", "ko", "en", "es", "pt", "fr", "de", "ru",
]

# job_id -> {"status": "running"|"done"|"error", "stage": str, "result": ..., "error": str, "updated_at": float}
JOBS = {}
JOBS_LOCK = threading.Lock()


class TranscribeReq(BaseModel):
    url: str
    prefer_lang: Optional[str] = "auto"   # auto | zh-Hant | zh-Hans | en | ja | ko
    convert_trad: Optional[bool] = True   # 是否自動將簡體中文轉為繁體中文


def to_traditional(text: str) -> str:
    if not text:
        return text
    try:
        from opencc import OpenCC
        cc = OpenCC("s2twp")
        return cc.convert(text)
    except Exception:
        return text


def extract_video_id(url: str):
    url = url.strip()
    m = VIDEO_ID_RE.search(url)
    if m:
        return m.group(1)
    if RAW_ID_RE.fullmatch(url):
        return url
    return None


def update_job(job_id: str, **kw):
    with JOBS_LOCK:
        if job_id in JOBS:
            JOBS[job_id].update(kw)
            JOBS[job_id]["updated_at"] = time.time()


def cleanup_jobs():
    now = time.time()
    with JOBS_LOCK:
        expired = [
            k for k, v in JOBS.items()
            if v["status"] != "running" and (now - v.get("updated_at", now) > 3600)
        ]
        for k in expired:
            JOBS.pop(k, None)
        finished = [k for k, v in JOBS.items() if v["status"] != "running"]
        if len(finished) > 100:
            for k in finished[:len(finished) - 100]:
                JOBS.pop(k, None)


def fetch_video_title(video_id: str) -> str:
    try:
        import yt_dlp
        opts = {
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "skip_download": True,
            "socket_timeout": 15,
        }
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(
                f"https://www.youtube.com/watch?v={video_id}", download=False
            )
            return info.get("title") or video_id
    except Exception:
        return video_id


def build_lang_prefs(prefer_lang: str):
    if not prefer_lang or prefer_lang == "auto":
        return LANG_PREFS
    mapping = {
        "zh-Hant": ["zh-Hant", "zh-Hant-TW", "zh-TW", "zh-HK", "zh-Hans", "zh-CN", "zh", "yue"],
        "zh-Hans": ["zh-Hans", "zh-CN", "zh", "zh-Hant", "zh-TW", "zh-HK"],
        "en": ["en", "en-US", "en-GB"],
        "ja": ["ja"],
        "ko": ["ko"],
    }
    head = mapping.get(prefer_lang, [prefer_lang])
    rest = [c for c in LANG_PREFS if c not in head]
    return head + rest


def try_captions(video_id: str, prefer_lang: str = "auto", convert_trad: bool = True):
    from youtube_transcript_api import YouTubeTranscriptApi

    api = YouTubeTranscriptApi()
    transcript_list = api.list(video_id)
    candidates = list(transcript_list)
    if not candidates:
        raise RuntimeError("找不到任何可用字幕")

    prefs = build_lang_prefs(prefer_lang)

    def rank(t):
        lang = t.language_code
        lang_score = prefs.index(lang) if lang in prefs else len(prefs)
        return (0 if not t.is_generated else 1, lang_score)

    candidates.sort(key=rank)
    picked = candidates[0]
    data = picked.fetch().to_raw_data()

    segments = []
    for seg in data:
        raw_text = seg.get("text", "").replace("\n", " ").strip()
        if not raw_text:
            continue
        if convert_trad and picked.language_code.startswith("zh"):
            raw_text = to_traditional(raw_text)
        segments.append({
            "start": round(float(seg["start"]), 2),
            "end": round(float(seg["start"]) + float(seg.get("duration", 0)), 2),
            "text": raw_text,
        })

    if not segments:
        raise RuntimeError("字幕內容為空")

    return {
        "source": "captions",
        "source_detail": "人工字幕" if not picked.is_generated else "自動生成字幕",
        "language": picked.language_code,
        "segments": segments,
    }


_whisper_model = None
_MODEL_LOCK = threading.Lock()


def get_whisper_model():
    global _whisper_model
    with _MODEL_LOCK:
        if _whisper_model is None:
            from faster_whisper import WhisperModel
            model_name = os.environ.get("WHISPER_MODEL", "base")
            _whisper_model = WhisperModel(model_name, device="cpu", compute_type="int8")
    return _whisper_model


def decode_audio_array(path: str, sr: int = 16000):
    """用 PyAV 將音訊解碼為 16kHz 單聲道 float32 numpy 陣列。"""
    import av
    import numpy as np

    container = av.open(path, mode="r")
    resampler = av.AudioResampler(format="s16", layout="mono", rate=sr)
    chunks = []
    try:
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray().reshape(-1))
    finally:
        container.close()
    if not chunks:
        raise RuntimeError("音訊解碼失敗，未取得任何音訊資料")
    audio = np.concatenate(chunks).astype(np.float32) / 32768.0
    return audio


def whisper_lang_hint(prefer_lang: str):
    if not prefer_lang or prefer_lang == "auto":
        return None
    if prefer_lang.startswith("zh"):
        return "zh"
    return prefer_lang


def try_whisper(video_id: str, prefer_lang: str = "auto", convert_trad: bool = True):
    import yt_dlp

    tmp = tempfile.mkdtemp(prefix="yt_audio_")
    try:
        outtmpl = os.path.join(tmp, "audio.%(ext)s")
        opts = {
            "format": "bestaudio[ext=m4a]/bestaudio[ext=webm]/bestaudio/best",
            "outtmpl": outtmpl,
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "socket_timeout": 25,
            "retries": 2,
        }
        cookie_file = os.environ.get("YTDLP_COOKIES_FILE", "").strip()
        if cookie_file and os.path.exists(cookie_file):
            opts["cookiefile"] = cookie_file

        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([f"https://www.youtube.com/watch?v={video_id}"])

        files = [p for p in Path(tmp).glob("audio.*") if p.is_file() and not p.name.endswith(".part")]
        if not files:
            raise RuntimeError("音訊下載失敗，未產生音訊檔案")
        audio_path = max(files, key=lambda p: p.stat().st_size)

        model = get_whisper_model()
        audio = decode_audio_array(str(audio_path))
        lang_hint = whisper_lang_hint(prefer_lang)
        segments_iter, info = model.transcribe(
            audio,
            language=lang_hint,
            vad_filter=True,
            beam_size=5,
        )
        segments = []
        for s in segments_iter:
            text = s.text.strip()
            if not text:
                continue
            if convert_trad and (info.language == "zh" or (lang_hint == "zh")):
                text = to_traditional(text)
            segments.append({
                "start": round(s.start, 2),
                "end": round(s.end, 2),
                "text": text,
            })
        if not segments:
            raise RuntimeError("語音識別未產生任何文字")

        return {
            "source": "whisper",
            "source_detail": "AI 語音識別（Whisper）",
            "language": info.language,
            "segments": segments,
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run_job(job_id: str, video_id: str, prefer_lang: str, convert_trad: bool):
    try:
        update_job(job_id, stage="正在抓取影片資訊…")
        title = fetch_video_title(video_id)

        errors = []
        update_job(job_id, stage="正在檢查並抓取影片字幕…")
        try:
            result = try_captions(video_id, prefer_lang=prefer_lang, convert_trad=convert_trad)
        except Exception as e:
            errors.append(f"字幕抓取失敗：{type(e).__name__}")
            update_job(job_id, stage="沒有可用字幕，改下載音訊並執行 AI 語音識別（視影片長度需數十秒至數分鐘）…")
            try:
                result = try_whisper(video_id, prefer_lang=prefer_lang, convert_trad=convert_trad)
            except Exception as e2:
                errors.append(f"AI 語音識別也失敗：{type(e2).__name__}: {e2}")
                update_job(
                    job_id,
                    status="error",
                    stage="轉錄失敗",
                    error="轉寫失敗：" + "；".join(errors),
                )
                cleanup_jobs()
                return

        result["video_id"] = video_id
        result["title"] = title
        update_job(job_id, status="done", stage="轉錄完成", result=result)
        cleanup_jobs()
    except Exception as e:
        update_job(job_id, status="error", stage="系統錯誤", error=f"內部錯誤：{type(e).__name__}: {e}")
        cleanup_jobs()


@app.get("/api/health")
def health():
    return {"ok": True, "model": os.environ.get("WHISPER_MODEL", "base")}


@app.post("/api/transcribe")
def transcribe(req: TranscribeReq):
    video_id = extract_video_id(req.url)
    if not video_id:
        raise HTTPException(
            status_code=400,
            detail="無法從連結中解析出影片 ID，請確認是有效的 YouTube 影片連結",
        )

    job_id = uuid.uuid4().hex[:16]
    with JOBS_LOCK:
        JOBS[job_id] = {
            "status": "running",
            "stage": "正在解析影片連結…",
            "updated_at": time.time(),
        }
    threading.Thread(
        target=run_job,
        args=(job_id, video_id, req.prefer_lang or "auto", bool(req.convert_trad)),
        daemon=True,
    ).start()
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="任務不存在或已過期")
        return dict(job)


@app.get("/")
def index():
    return FileResponse(BASE / "static" / "index.html")


app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
