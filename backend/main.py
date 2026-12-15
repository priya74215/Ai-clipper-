
import os
import shutil
import tempfile
import logging
import subprocess
import zipfile
import array
import statistics
import json
import math
import time

from google import genai

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="AI Clipper API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_UPLOAD_SIZE = 500 * 1024 * 1024
MAX_VIDEO_DURATION = 1200
VIDEO_FORMATS = {
    "9:16": "scale=720:1280:force_original_aspect_ratio=increase,crop=720:1280",
    "16:9": "scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720",
    "1:1": "scale=1080:1080:force_original_aspect_ratio=increase,crop=1080:1080",
}


def run_command(command, timeout=900):
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout
        )
    except subprocess.TimeoutExpired:
        raise HTTPException(
            status_code=504,
            detail="Video processing timed out."
        )

    return result


def save_upload(video, path):
    with open(path, "wb") as output:
        shutil.copyfileobj(video.file, output)

    size = os.path.getsize(path)

    if size == 0:
        raise HTTPException(status_code=400, detail="Empty video file.")

    if size > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Video must be under 500 MB."
        )


def get_duration(path):
    result = run_command([
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        path
    ], timeout=30)

    if result.returncode != 0:
        raise HTTPException(
            status_code=400,
            detail="Could not read video."
        )

    try:
        duration = float(result.stdout.strip())
    except (ValueError, TypeError):
        raise HTTPException(
            status_code=400,
            detail="Invalid video duration."
        )

    if not math.isfinite(duration) or duration <= 0:
        raise HTTPException(
            status_code=400,
            detail="Invalid video duration."
        )

    return duration


def get_gemini_highlights(audio_path, duration, clip_count, clip_length):

    if (
        not math.isfinite(duration)
        or not math.isfinite(clip_length)
        or duration <= 0
        or clip_length <= 0
        or clip_count < 1
        or clip_length > duration
    ):
        logger.error("Invalid Gemini highlight parameters.")
        return None

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        logger.error("GEMINI_API_KEY is missing!")
        return None

    logger.info("Gemini API key found. Starting Gemini analysis.")

    client = None
    uploaded = None

    try:
        client = genai.Client(api_key=api_key)

        uploaded = client.files.upload(file=audio_path)
        logger.info("Audio uploaded to Gemini successfully.")

        for _ in range(30):
            state = getattr(uploaded.state, "name", str(uploaded.state))
            state = state.upper()

            if state == "ACTIVE":
                break

            if state == "FAILED":
                logger.error("Gemini audio processing failed.")
                return None

            time.sleep(3)
            uploaded = client.files.get(name=uploaded.name)
        else:
            logger.error("Gemini audio processing timed out.")
            return None

        prompt = f"""
        Listen carefully to this audio and identify meaningful highlights.

        Total audio duration: {duration} seconds.
        Required number of clips: {clip_count}.
        Duration of each clip: {clip_length} seconds.

        Find up to {clip_count * 3} candidate highlights.
        Prefer meaningful statements, interesting discussions,
        important explanations, and engaging moments.

        Avoid selecting moments only because they are loud.

        IMPORTANT:
        - Start must be a numeric number of seconds.
        - Start is measured from the beginning of the audio.
        - Do not return timestamps in MM:SS format.
        - Every start must allow a complete clip of {clip_length} seconds.
        - Return candidates in order of importance.
        - Return JSON only.

        Required JSON structure:
        {{
            "highlights": [
                {{
                    "start": 10.0,
                    "reason": "Interesting statement"
                }}
            ]
        }}
        """

        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[uploaded, prompt],
            config={"response_mime_type": "application/json"}
        )

        logger.info("Gemini response received successfully.")

        if not response.text:
            logger.warning("Gemini returned an empty response.")
            return None

        data = json.loads(response.text)

        if not isinstance(data, dict):
            logger.warning("Invalid Gemini JSON structure.")
            return None

        highlights = data.get("highlights")

        if not isinstance(highlights, list):
            logger.warning("Gemini highlights list is missing.")
            return None

        selected = []
        valid_count = 0

        for item in highlights:

            if not isinstance(item, dict):
                continue

            try:
                start = float(item.get("start"))
            except (TypeError, ValueError):
                continue

            if not math.isfinite(start):
                continue

            if start < -0.05 or start > duration - clip_length + 0.05:
                continue

            start = max(
                0.0,
                min(start, duration - clip_length)
            )

            valid_count += 1

            if all(
                abs(start - old) >= clip_length - 0.05
                for old in selected
            ):
                selected.append(start)

            if len(selected) >= clip_count:
                break

        logger.info(
            "Gemini highlights: received=%d, valid=%d, selected=%d, required=%d",
            len(highlights),
            valid_count,
            len(selected),
            clip_count
        )

        if len(selected) != clip_count:
            logger.warning(
                "Gemini returned insufficient non-overlapping highlights."
            )
            return None

        logger.info("Gemini AI highlights selected successfully.")

        return sorted(selected)

    except Exception as e:
        logger.exception("Gemini highlight generation failed: %s", e)
        return None

    finally:
        if client and uploaded:
            try:
                client.files.delete(name=uploaded.name)
            except Exception:
                logger.warning("Could not delete temporary Gemini audio file.")
                


def create_video(input_path, output_path, start, length, video_format):
    result = run_command([
        "ffmpeg",
        "-y",
        "-ss", str(start),
        "-i", input_path,
        "-t", str(length),
        "-vf", VIDEO_FORMATS[video_format],
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "23",
        "-c:a", "aac",
        "-movflags", "+faststart",
        "-pix_fmt", "yuv420p",
        "-threads", "2",
        output_path
    ], timeout=900)

    if result.returncode != 0 or not os.path.isfile(output_path):
        raise HTTPException(
            status_code=500,
            detail="Video processing failed. Try another video."
        )


@app.get("/")
def home():
    return {
        "service": "AI Clipper",
        "status": "running",
        "version": "2.0.0"
    }


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/clip")
def create_clip(
    video: UploadFile = File(...),
    mode: str = Form("Manual"),
    start: float = Form(0),
    end: float = Form(60),
    video_format: str = Form("9:16")
):
    temp_dir = None

    try:
        if mode != "Manual":
            raise HTTPException(
                status_code=501,
                detail="Use Manual mode. Automatic mode has a separate endpoint."
            )

        if not video.content_type or not video.content_type.startswith("video/"):
            raise HTTPException(
                status_code=400,
                detail="Invalid video file."
            )

        if video_format not in VIDEO_FORMATS:
            raise HTTPException(
                status_code=400,
                detail="Invalid video format."
            )

        if start < 0 or end <= start:
            raise HTTPException(
                status_code=400,
                detail="Invalid start or end time."
            )

        temp_dir = tempfile.mkdtemp(prefix="clip_")
        input_path = os.path.join(temp_dir, "input_video")
        output_path = os.path.join(temp_dir, "AI_Clip.mp4")

        save_upload(video, input_path)

        duration = get_duration(input_path)

        if end > duration:
            raise HTTPException(
                status_code=400,
                detail="End time exceeds video duration."
            )

        create_video(
            input_path,
            output_path,
            start,
            end - start,
            video_format
        )

        response = FileResponse(
            output_path,
            media_type="video/mp4",
            filename="AI_Clip.mp4",
            background=BackgroundTask(
                shutil.rmtree,
                temp_dir,
                ignore_errors=True
            )
        )

        temp_dir = None
        return response

    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Manual clipping failed."
        )
    finally:
        video.file.close()
        if temp_dir:
            shutil.rmtree(temp_dir, ignore_errors=True)


@app.post("/auto-clip")
def automatic_clips(
    video: UploadFile = File(...),
    video_format: str = Form("9:16"),
    clip_count: int = Form(5)
):
    temp_dir = None

    try:
        if not video.content_type or not video.content_type.startswith("video/"):
            raise HTTPException(
                status_code=400,
                detail="Invalid video file."
            )

        if video_format not in VIDEO_FORMATS:
            raise HTTPException(
                status_code=400,
                detail="Invalid video format."
            )

        if clip_count < 1 or clip_count > 10:
            raise HTTPException(
                status_code=400,
                detail="Choose 1 to 10 clips."
            )

        temp_dir = tempfile.mkdtemp(prefix="auto_clip_")
        input_path = os.path.join(temp_dir, "input_video.mp4")
        clips_dir = os.path.join(temp_dir, "clips")
        output_path = os.path.join(temp_dir, "AI_Highlights.zip")

        os.makedirs(clips_dir)

        save_upload(video, input_path)
        duration = get_duration(input_path)

        if duration < 12:
            raise HTTPException(
                status_code=400,
                detail="Video must be at least 12 seconds long."
            )

        if duration > MAX_VIDEO_DURATION:
            raise HTTPException(
                status_code=400,
                detail="Video must be 20 minutes or less."
            )

        audio_result = subprocess.run(
            [
                "ffmpeg",
                "-v", "error",
                "-i", input_path,
                "-vn",
                "-ac", "1",
                "-ar", "8000",
                "-f", "s16le",
                "pipe:1"
            ],
            capture_output=True,
            timeout=180
        )

        if audio_result.returncode != 0 or not audio_result.stdout:
            raise HTTPException(
                status_code=400,
                detail="Audio analysis failed. A video with audio is required."
            )

        audio = array.array("h")
        raw_audio = audio_result.stdout
        audio.frombytes(raw_audio[:len(raw_audio) - len(raw_audio) % 2])

        window = 8000 * 3
        scores = []

        for position in range(0, len(audio) - window + 1, window):
            chunk = audio[position:position + window]

            if chunk:
                score = sum(abs(value) for value in chunk) / len(chunk)
                scores.append((position / 8000, score))

        if not scores:
            raise HTTPException(
                status_code=400,
                detail="Could not analyze audio."
            )

        average = statistics.mean(score for _, score in scores)

        if average <= 0:
            ranked = []
        else:
            ranked = sorted(
                scores,
                key=lambda item: item[1],
                reverse=True
            )

        clip_length = min(30.0, duration / clip_count)
        fallback_selected = []


        for moment, score in ranked:
            if score < average * 1.2:
                continue

            start = max(
                0.0,
                min(
                    moment + 1.5 - clip_length / 2,
                    duration - clip_length
                )
            )

            if all(
                abs(start - previous) >= clip_length
                for previous in fallback_selected
            ):
                fallback_selected.append(start)

            if len(fallback_selected) >= clip_count:
                break

        if len(fallback_selected) < clip_count:
            if clip_count == 1:
                fallback_selected = [0.0]
            else:
                fallback_selected = [
                    index * (duration - clip_length) / (clip_count - 1)
                    for index in range(clip_count)
                ]

        audio_path = os.path.join(temp_dir, "gemini_audio.mp3")

        try:
            gemini_audio_result = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v", "error",
                    "-i", input_path,
                    "-vn",
                    "-ac", "1",
                    "-ar", "16000",
                    "-b:a", "64k",
                    audio_path
                ],
                capture_output=True,
                timeout=180
            )
        except subprocess.TimeoutExpired:
            gemini_audio_result = None

        selected = fallback_selected



        if (
            gemini_audio_result is not None
            and gemini_audio_result.returncode == 0
            and os.path.isfile(audio_path)
        ):
            gemini_selected = get_gemini_highlights(
                audio_path,
                duration,
                clip_count,
                clip_length
            )

            if gemini_selected is not None:
                selected = gemini_selected
                logger.info("Gemini AI highlights selected successfully.")
            else:
                logger.warning("Gemini highlights unavailable. Using fallback.")
        else:
            logger.warning("Gemini audio preparation failed. Using fallback.")

        for index, start in enumerate(selected, 1):
            output = os.path.join(
                clips_dir,
                f"clip_{index}.mp4"
            )

            create_video(
                input_path,
                output,
                start,
                clip_length,
                video_format
            )

        with zipfile.ZipFile(
            output_path,
            "w",
            compression=zipfile.ZIP_DEFLATED
        ) as archive:
            for filename in sorted(os.listdir(clips_dir)):
                full_path = os.path.join(clips_dir, filename)
                archive.write(full_path, arcname=filename)

        response = FileResponse(
            output_path,
            media_type="application/zip",
            filename="AI_Highlights.zip",
            background=BackgroundTask(
                shutil.rmtree,
                temp_dir,
                ignore_errors=True
            )
        )

        temp_dir = None
        return response

    except HTTPException:
        raise
    except subprocess.TimeoutExpired:
        raise HTTPException(
            status_code=504,
            detail="Audio analysis timed out."
        )
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Automatic clipping failed."
        )
    finally:
        video.file.close()
        if temp_dir:
            shutil.rmtree(temp_dir, ignore_errors=True)
                
