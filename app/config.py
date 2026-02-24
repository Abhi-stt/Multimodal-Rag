import os
from pathlib import Path
from dotenv import load_dotenv

env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

QDRANT_PATH = os.getenv("QDRANT_PATH", "./qdrant_data")

COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "multimodel_rag")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")

OLLAMA_URL = os.getenv("OLLAMA_HOST", "http://localhost:11434/api/generate")
OLLAMA_CHAT_URL = os.getenv("OLLAMA_CHAT_URL", "http://localhost:11434/api/chat")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
VISION_MODEL = os.getenv("VISION_MODEL", "llava")

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")

UPLOAD_DIR = os.getenv("UPLOAD_DIR", "uploads")
