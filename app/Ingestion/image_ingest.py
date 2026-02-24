import uuid
import base64
import io
import logging
import requests
import pytesseract
from PIL import Image
from app.embeddings.text_embedding import embed_text
from app.vectorstore.qdrant_client import add_point
from app.config import OLLAMA_CHAT_URL, VISION_MODEL

logger = logging.getLogger(__name__)

MAX_IMAGE_DIMENSION = 1024


def _prepare_image_base64(image_path: str) -> str:
    """Load image, resize if too large, return base64 PNG."""
    img = Image.open(image_path).convert("RGB")

    if max(img.size) > MAX_IMAGE_DIMENSION:
        img.thumbnail((MAX_IMAGE_DIMENSION, MAX_IMAGE_DIMENSION), Image.LANCZOS)
        logger.info(f"Resized image to {img.size} for LLaVA processing")

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _extract_text_ocr(image_path: str) -> str:
    """Extract all text from the image using Tesseract OCR."""
    img = Image.open(image_path)
    text = pytesseract.image_to_string(img)
    return " ".join(text.split()).strip()


def _describe_with_llava(image_path: str, prompt: str) -> str:
    """Send image to LLaVA via Ollama and get a description."""
    img_b64 = _prepare_image_base64(image_path)

    response = requests.post(
        OLLAMA_CHAT_URL,
        json={
            "model": VISION_MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": [img_b64],
                }
            ],
            "stream": False,
        },
        timeout=180,
    )

    if response.status_code != 200:
        error_detail = response.text[:500]
        logger.error(f"LLaVA returned {response.status_code}: {error_detail}")
        response.raise_for_status()

    return response.json()["message"]["content"]


def ingest_image(image_path: str):
    """Analyze image using LLaVA + OCR, embed, and store in Qdrant."""

    llava_description = _describe_with_llava(
        image_path,
        "Describe this image in detail. Include: what type of image it is "
        "(photo, diagram, chart, screenshot, etc.), all visible objects, "
        "any text you can read, the layout and structure, colors, and "
        "what the image is trying to convey. Be thorough and specific.",
    )

    ocr_text = _extract_text_ocr(image_path)

    parts = [f"Image analysis: {llava_description}"]

    if ocr_text:
        parts.append(f"Extracted text (OCR): {ocr_text}")

    full_description = "\n\n".join(parts)

    vector = embed_text(full_description)

    payload = {
        "type": "image",
        "source": image_path,
        "text": full_description,
    }
    add_point(str(uuid.uuid4()), vector, payload)

    return full_description
