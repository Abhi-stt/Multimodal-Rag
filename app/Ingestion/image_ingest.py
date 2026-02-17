import uuid
import pytesseract
from PIL import Image
from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration,
    BlipForQuestionAnswering,
)
from app.embeddings.text_embedding import embed_text
from app.vectorstore.qdrant_client import add_point

# Captioning model
cap_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
cap_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

# VQA model
vqa_processor = BlipProcessor.from_pretrained("Salesforce/blip-vqa-base")
vqa_model = BlipForQuestionAnswering.from_pretrained("Salesforce/blip-vqa-base")

CAPTION_PROMPTS = [
    "a photograph of",
    "this image contains",
    "the main subject is",
    "this is a detailed image of",
    "the scene shows",
]

VQA_QUESTIONS = [
    "What is in this image?",
    "What are the main objects in this image?",
    "What colors are visible?",
    "What is happening in this image?",
    "What type of image is this?",
]


def _generate_caption(image, text=None):
    if text:
        inputs = cap_processor(image, text=text, return_tensors="pt")
    else:
        inputs = cap_processor(image, return_tensors="pt")
    out = cap_model.generate(**inputs, max_new_tokens=80, num_beams=5, early_stopping=True)
    return cap_processor.decode(out[0], skip_special_tokens=True)


def _answer_question(image, question):
    inputs = vqa_processor(image, question, return_tensors="pt")
    out = vqa_model.generate(**inputs, max_new_tokens=50)
    return vqa_processor.decode(out[0], skip_special_tokens=True)


def _extract_text_ocr(image_path: str) -> str:
    """Extract all text from the image using Tesseract OCR."""
    img = Image.open(image_path)
    text = pytesseract.image_to_string(img)
    return " ".join(text.split()).strip()


def ingest_image(image_path: str):
    """Generate a rich description using OCR + captioning + VQA, then store in Qdrant."""
    raw_image = Image.open(image_path).convert("RGB")

    # 1. OCR - Extract text from image (critical for diagrams, charts, screenshots)
    ocr_text = _extract_text_ocr(image_path)

    # 2. General caption
    general_caption = _generate_caption(raw_image)

    # 3. Conditional captions
    conditional_captions = set()
    for prompt in CAPTION_PROMPTS:
        cap = _generate_caption(raw_image, text=prompt)
        if cap:
            conditional_captions.add(cap)

    # 4. VQA answers
    vqa_answers = []
    for question in VQA_QUESTIONS:
        answer = _answer_question(raw_image, question)
        if answer and answer.strip():
            vqa_answers.append(f"Q: {question} A: {answer}")

    # Build rich description
    parts = []

    if ocr_text:
        parts.append(f"Text found in image: {ocr_text}")

    parts.append(f"Image description: {general_caption}.")

    if conditional_captions:
        parts.append("Additional details: " + ". ".join(conditional_captions) + ".")

    if vqa_answers:
        parts.append("Visual analysis: " + " | ".join(vqa_answers))

    full_description = "\n".join(parts)

    vector = embed_text(full_description)

    payload = {
        "type": "image",
        "source": image_path,
        "text": full_description,
    }
    add_point(str(uuid.uuid4()), vector, payload)

    return full_description
