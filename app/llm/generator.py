import requests
from app.config import OLLAMA_URL, OLLAMA_MODEL


def generate_answer(context: str, question: str) -> str:
    """Send context + question to Ollama and return the generated answer."""
    prompt = f"""You are a helpful multimodal AI assistant that answers questions based on uploaded documents, images, and videos.

Instructions:
- Answer the question using ONLY the context provided below.
- If the context contains image descriptions or visual analysis, describe the image in detail as if you can see it.
- If the context contains document text, summarize and explain it clearly.
- If the context contains video transcripts, explain the content thoroughly.
- Be specific, detailed, and informative in your answers.
- If you cannot answer from the context, say so honestly.

Context:
{context}

Question:
{question}

Answer:
"""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
        },
        timeout=120,
    )
    response.raise_for_status()

    return response.json()["response"]
