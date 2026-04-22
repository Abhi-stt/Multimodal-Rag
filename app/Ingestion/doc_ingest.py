import os
import uuid

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.chunking import get_text_splitter_params
from app.embeddings.text_embedding import embed_text
from app.vectorstore import add_point


def extract_text_from_file(file_path: str) -> str:
    """Extract text from various document formats using unstructured."""
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".txt":
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()

    from unstructured.partition.auto import partition
    elements = partition(filename=file_path)
    return "\n\n".join([str(el) for el in elements])


def ingest_documents(file_path: str, source: str):
    """Extract text, split into chunks, embed each chunk, and store in Qdrant."""
    text = extract_text_from_file(file_path)

    if not text.strip():
        raise ValueError("No text could be extracted from the document.")

    cs, ov = get_text_splitter_params()
    splitter = RecursiveCharacterTextSplitter(chunk_size=cs, chunk_overlap=ov)
    chunks = splitter.split_text(text)

    for chunk in chunks:
        vector = embed_text(chunk)
        payload = {
            "type": "document",
            "source": source,
            "text": chunk,
        }
        add_point(str(uuid.uuid4()), vector, payload)

    return len(chunks)
