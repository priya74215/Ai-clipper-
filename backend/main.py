
import os
import shutil
import tempfile
import subprocess

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

app = FastAPI(title="AI Clipper API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    return {
        "service": "AI Clipper",
        "status": "running"
    }

@app.get("/health")
def health():
    return {"ok": True}


@app.post("/clip")
async def create_clip(
    video: UploadFile = File(...),
    mode: str = Form("Manual"),
    start: float = Form(0),
    end: float = Form(60),
    video_format: str = Form("9:16")
):
    if mode != "Manual":
        raise HTTPException(
            status_code=501,
            detail="AI clipping is not available yet. Please use Manual mode."
        )

    if not video.content_type or not video.content_type.startswith("video/"):
        raise HTTPException(status_code=400, detail="Invalid video file.")

    if start < 0 or end <= start:
        raise HTTPException(status_code=400, detail="Invalid start or end time.")

    formats = {
        "9:16": "scale=720:1280:force_original_aspect_ratio=increase,crop=720:1280",
        "16:9": "scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720",
        "1:1": "scale=1080:1080:force_original_aspect_ratio=increase,crop=1080:1080"
    }

    if video_format not in formats:
        raise HTTPException(status_code=400, detail="Invalid video format.")

    temp_dir = tempfile.mkdtemp(prefix="clip_")
    input_path = os.path.join(temp_dir, "input_video")
    output_path = os.path.join(temp_dir, "clip.mp4")

    try:
        with open(input_path, "wb") as output_file:
            shutil.copyfileobj(video.file, output_file)

        if os.path.getsize(input_path) > 500 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="Video must be under 500 MB."
            )

        command = [
            "ffmpeg",
            "-y",
            "-ss", str(start),
            "-i", input_path,
            "-t", str(end - start),
            "-vf", formats[video_format],
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "23",
            "-c:a", "aac",
            "-movflags", "+faststart",
            output_path
        ]

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=900
        )

        if result.returncode != 0 or not os.path.exists(output_path):
            raise HTTPException(
                status_code=500,
                detail="Video processing failed. Try another video."
            )

        return FileResponse(
            output_path,
            media_type="video/mp4",
            filename="AI_Clip.mp4",
            background=BackgroundTask(
                shutil.rmtree, temp_dir, ignore_errors=True
            )
        )

    except subprocess.TimeoutExpired:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise HTTPException(
            status_code=504,
            detail="Video processing timed out."
        )

    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise

    finally:
        await video.close()
        
