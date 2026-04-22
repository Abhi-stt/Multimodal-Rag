import os
from pathlib import Path

from dotenv import load_dotenv

env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

QDRANT_PATH = os.getenv("QDRANT_PATH", "./qdrant_data")

COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "multimodel_rag")
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)
# sentence_transformers | onnx
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "sentence_transformers").lower()
# qdrant | faiss
VECTOR_BACKEND = os.getenv("VECTOR_BACKEND", "qdrant").lower()

# ONNX artifact (FP32 or INT8); quant path can override via ONNX_MODEL_PATH
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", "./artifacts/models"))
ONNX_MODEL_PATH = os.getenv(
    "ONNX_MODEL_PATH",
    str(
        ARTIFACTS_DIR
        / "minilm_fp32_onnx"
        / "model.onnx"
    ),
)

FAISS_DATA_DIR = Path(os.getenv("FAISS_DATA_DIR", "./faiss_data"))
FAISS_INDEX_FILE = os.getenv("FAISS_INDEX_FILE", str(FAISS_DATA_DIR / "index.faiss"))
FAISS_SQLITE_PATH = os.getenv("FAISS_SQLITE_PATH", str(FAISS_DATA_DIR / "metadata.db"))
# flat | hnsw | ivf | auto (auto uses FAISS_EXPECTED_CHUNKS when creating a new index)
FAISS_INDEX_TYPE = os.getenv("FAISS_INDEX_TYPE", "auto").lower()
FAISS_EXPECTED_CHUNKS = int(os.getenv("FAISS_EXPECTED_CHUNKS", "0"))
FAISS_HNSW_M = int(os.getenv("FAISS_HNSW_M", "32"))
FAISS_HNSW_EF_CONSTRUCTION = int(os.getenv("FAISS_HNSW_EF_CONSTRUCTION", "200"))
FAISS_IVF_NLIST = int(os.getenv("FAISS_IVF_NLIST", "4096"))
FAISS_IVF_NPROBE = int(os.getenv("FAISS_IVF_NPROBE", "16"))

OLLAMA_URL = os.getenv("OLLAMA_HOST", "http://localhost:11434/api/generate")
OLLAMA_CHAT_URL = os.getenv("OLLAMA_CHAT_URL", "http://localhost:11434/api/chat")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
VISION_MODEL = os.getenv("VISION_MODEL", "llava")

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")

UPLOAD_DIR = os.getenv("UPLOAD_DIR", "uploads")

# Chunking: smaller for ONNX/FAISS fast path
STANDARD_CHUNK_SIZE = int(os.getenv("STANDARD_CHUNK_SIZE", "1000"))
STANDARD_CHUNK_OVERLAP = int(os.getenv("STANDARD_CHUNK_OVERLAP", "200"))
FAST_CHUNK_SIZE = int(os.getenv("FAST_CHUNK_SIZE", "512"))
FAST_CHUNK_OVERLAP = int(os.getenv("FAST_CHUNK_OVERLAP", "64"))
# Tokenizer / ONNX max length (aggressive default for latency)
EMBED_MAX_LENGTH = int(os.getenv("EMBED_MAX_LENGTH", "256"))


def _optional_int(name: str) -> int | None:
    v = os.getenv(name)
    if v is None or v.strip() == "":
        return None
    return int(v)


ORT_INTRA_OP_NUM_THREADS = _optional_int("ORT_INTRA_OP_NUM_THREADS")
ORT_INTER_OP_NUM_THREADS = _optional_int("ORT_INTER_OP_NUM_THREADS")


def _optional_bool(name: str, default: bool = False) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


AUTO_RUN_REPORTS_ON_UPLOAD = _optional_bool("AUTO_RUN_REPORTS_ON_UPLOAD", True)
