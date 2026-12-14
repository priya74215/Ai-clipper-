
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
        @app.post("/auto-clip")
async def automatic_clips(
    video: UploadFile = File(...),
    video_format: str = Form("9:16"),
    clip_count: int = Form(5)
):
    if not video.content_type or not video.content_type.startswith("video/"):
        raise HTTPException(status_code=400, detail="Invalid video file.")

    if video_format not in ["9:16", "16:9", "1:1"]:
        raise HTTPException(status_code=400, detail="Invalid video format.")

    if clip_count < 1 or clip_count > 10:
        raise HTTPException(status_code=400, detail="Choose 1 to 10 clips.")

    temp_dir = tempfile.mkdtemp(prefix="auto_clip_")
    clips_dir = os.path.join(temp_dir, "clips")
    os.makedirs(clips_dir)

    input_path = os.path.join(temp_dir, "input_video.mp4")
    output_path = os.path.join(temp_dir, "highlights.zip")

    try:
        with open(input_path, "wb") as f:
            shutil.copyfileobj(video.file, f)

        if os.path.getsize(input_path) > 500 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Video must be under 500 MB.")

        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries",
             "format=duration", "-of",
             "default=noprint_wrappers=1:nokey=1", input_path],
            capture_output=True, text=True, timeout=30
        )

        if probe.returncode != 0:
            raise HTTPException(status_code=400, detail="Could not read video.")

        try:
            duration = float(probe.stdout.strip())
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid video duration.")

        if duration < 12:
            raise HTTPException(status_code=400, detail="Video must be at least 12 seconds long.")

        if duration > 1200:
            raise HTTPException(status_code=400, detail="Video must be 20 minutes or less.")

        sample = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", input_path,
             "-vn", "-ac", "1", "-ar", "8000",
             "-f", "s16le", "pipe:1"],
            capture_output=True, timeout=180
        )

        if sample.returncode != 0 or not sample.stdout:
            raise HTTPException(status_code=400, detail="Audio analysis failed. Video needs an audio track.")

        import array
        import statistics

        audio = array.array("h")
        audio.frombytes(sample.stdout[:len(sample.stdout) - len(sample.stdout) % 2])

        window = 8000 * 3
        scores = []

        for pos in range(0, len(audio) - window + 1, window):
            chunk = audio[pos:pos + window]
            if chunk:
                scores.append((
                    pos / 8000,
                    sum(abs(x) for x in chunk) / len(chunk)
                ))

        if not scores:
            raise HTTPException(status_code=400, detail="Could not analyze audio.")

        average = statistics.mean(score for _, score in scores)
        ranked = sorted(scores, key=lambda x: x[1], reverse=True)

        selected = []
        clip_length = min(30, duration)

        for moment, score in ranked:
            if score < average * 1.2:
                continue

            start = max(0, min(moment + 1.5 - clip_length / 2, duration - clip_length))

            if all(abs(start - old) >= clip_length for old in selected):
                selected.append(start)

            if len(selected) >= clip_count:
                break

        if not selected:
            selected = [max(0, (duration - clip_length) / 2)]

        formats = {
            "9:16": "scale=720:1280:force_original_aspect_ratio=increase,crop=720:1280",
            "16:9": "scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720",
            "1:1": "scale=1080:1080:force_original_aspect_ratio=increase,crop=1080:1080"
        }

        for index, start in enumerate(selected, 1):
            output = os.path.join(clips_dir, f"clip_{index}.mp4")

            result = subprocess.run(
                ["ffmpeg", "-y", "-ss", str(start), "-i", input_path,
                 "-t", str(clip_length), "-vf", formats[video_format],
                 "-c:v", "libx264", "-preset", "veryfast",
                 "-crf", "23", "-c:a", "aac", output],
                capture_output=True, text=True, timeout=300
            )

            if result.returncode != 0:
                raise HTTPException(status_code=500, detail="Could not create a highlight clip.")

        shutil.make_archive(
            os.path.join(temp_dir, "highlights"),
            "zip",
            clips_dir
        )

        return FileResponse(
            output_path,
            media_type="application/zip",
            filename="AI_Highlights.zip",
            background=BackgroundTask(shutil.rmtree, temp_dir, ignore_errors=True)
        )

    except HTTPException:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
    except subprocess.TimeoutExpired:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise HTTPException(status_code=504, detail="Video processing timed out.")
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail="Automatic clipping failed.")
    finally:
        await video.close()


