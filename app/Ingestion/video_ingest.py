import uuid
import subprocess
import os
import json
import tempfile
import pytesseract
from PIL import Image
from faster_whisper import WhisperModel
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.chunking import get_text_splitter_params
from app.embeddings.text_embedding import embed_text
from app.vectorstore import add_point
from app.config import WHISPER_MODEL

model = WhisperModel(WHISPER_MODEL, compute_type="int8")


def _has_audio_stream(video_path: str) -> bool:
    """Check if a video file contains an audio stream."""
    result = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", video_path],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        return False
    try:
        data = json.loads(result.stdout)
        return any(s.get("codec_type") == "audio" for s in data.get("streams", []))
    except (json.JSONDecodeError, KeyError):
        return False


def _extract_audio(video_path: str) -> str:
    """Extract audio from video file to a temp WAV file."""
    audio_path = os.path.join(
        tempfile.gettempdir(),
        os.path.splitext(os.path.basename(video_path))[0] + "_audio.wav",
    )
    result = subprocess.run(
        ["ffmpeg", "-y", "-i", video_path, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", audio_path],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg audio extraction failed: {result.stderr.strip()}")
    return audio_path


def _transcribe_audio(audio_path: str) -> str:
    """Transcribe audio using Whisper."""
    segments, _ = model.transcribe(audio_path, beam_size=5)
    parts = []
    for segment in segments:
        text = segment.text.strip()
        if text:
            parts.append(f"[{segment.start:.1f}s-{segment.end:.1f}s] {text}")
    return "\n".join(parts)


def _extract_keyframes_ocr(video_path: str, interval_sec: int = 5) -> str:
    """Extract frames at intervals and run OCR to read on-screen text."""
    tmp_dir = tempfile.mkdtemp(prefix="video_frames_")
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", video_path, "-vf", f"fps=1/{interval_sec}", f"{tmp_dir}/frame_%04d.png"],
            capture_output=True, text=True,
        )

        all_text = []
        seen_text = set()
        frame_files = sorted(f for f in os.listdir(tmp_dir) if f.endswith(".png"))

        for i, frame_file in enumerate(frame_files):
            frame_path = os.path.join(tmp_dir, frame_file)
            img = Image.open(frame_path)
            text = pytesseract.image_to_string(img).strip()
            text_clean = " ".join(text.split())

            if text_clean and text_clean not in seen_text:
                timestamp = i * interval_sec
                all_text.append(f"[{timestamp}s] {text_clean}")
                seen_text.add(text_clean)

        return "\n".join(all_text)
    finally:
        for f in os.listdir(tmp_dir):
            os.remove(os.path.join(tmp_dir, f))
        os.rmdir(tmp_dir)


def ingest_video(video_path: str):
    """Process video: transcribe audio if available, OCR keyframes for screen text."""
    has_audio = _has_audio_stream(video_path)
    video_name = os.path.basename(video_path)
    full_content = ""

    # 1. Transcribe audio if available
    audio_transcript = ""
    if has_audio:
        audio_path = None
        try:
            audio_path = _extract_audio(video_path)
            audio_transcript = _transcribe_audio(audio_path)
        finally:
            if audio_path and os.path.exists(audio_path):
                os.remove(audio_path)

    # 2. Extract text from keyframes via OCR
    screen_text = _extract_keyframes_ocr(video_path)

    # 3. Combine both sources
    parts = []
    if audio_transcript:
        parts.append(f"Audio transcript from '{video_name}':\n{audio_transcript}")
    if screen_text:
        parts.append(f"On-screen text from '{video_name}':\n{screen_text}")

    full_content = "\n\n".join(parts)

    if not full_content.strip():
        raise ValueError("No content could be extracted from the video (no audio and no readable text on screen).")

    # 4. Chunk and store
    cs, ov = get_text_splitter_params()
    splitter = RecursiveCharacterTextSplitter(chunk_size=cs, chunk_overlap=ov)
    chunks = splitter.split_text(full_content)

    for i, chunk in enumerate(chunks):
        chunk_text = f"Video content from '{video_name}' (part {i+1}/{len(chunks)}):\n{chunk}"
        vector = embed_text(chunk_text)
        payload = {
            "type": "video",
            "source": video_path,
            "text": chunk_text,
        }
        add_point(str(uuid.uuid4()), vector, payload)

    return full_content
