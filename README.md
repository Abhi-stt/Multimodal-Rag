# MultiModel RAG System

A Retrieval-Augmented Generation (RAG) system that can ingest and answer questions from **documents**, **images**, and **videos** — all through a single conversational interface.

Upload a PDF, a screenshot, or a screen recording, then ask questions about them in natural language. The system retrieves the most relevant content and generates accurate answers using a local LLM.

---

## Features

- **Document Ingestion** — Upload `.txt`, `.pdf`, `.docx`, `.csv`, `.md`, `.html`, and other formats. Text is extracted, chunked, embedded, and stored for retrieval.
- **Image Understanding** — Upload images (`.jpg`, `.png`, `.webp`). LLaVA (multimodal vision model) generates detailed descriptions, and OCR extracts on-screen text (ideal for diagrams, charts, screenshots).
- **Video Processing** — Upload videos (`.mp4`, `.wav`, `.mp3`). Audio is transcribed via Whisper. For silent screen recordings, keyframes are extracted and OCR reads on-screen text.
- **Conversational Chat** — Ask follow-up questions in a persistent chat interface. Filter answers by specific source files.
- **Source Management** — View upload history, select sources to query, and remove sources you no longer need.
- **Fully Local** — Runs entirely on your machine. No data leaves your system. Uses Ollama for LLM inference and Qdrant (local file storage) for vectors.

---

## Architecture

```
                    ┌──────────────┐
                    │  Streamlit   │
                    │   Frontend   │
                    └──────┬───────┘
                           │ HTTP
                    ┌──────▼───────┐
                    │   FastAPI    │
                    │   Backend    │
                    └──────┬───────┘
                           │
          ┌────────────────┼────────────────┐
          │                │                │
   ┌──────▼──────┐  ┌─────▼──────┐  ┌──────▼──────┐
   │  Document   │  │   Image    │  │   Video     │
   │  Ingestion  │  │  Ingestion │  │  Ingestion  │
   │             │  │            │  │             │
   │ unstructured│  │ LLaVA +    │  │ Whisper +   │
   │ + chunking  │  │ OCR        │  │ OCR frames  │
   └──────┬──────┘  └─────┬──────┘  └──────┬──────┘
          │                │                │
          └────────────────┼────────────────┘
                           │
                  ┌────────▼────────┐
                  │  BGE Embeddings │
                  │  (768-dim)      │
                  └────────┬────────┘
                           │
                  ┌────────▼────────┐
                  │  Qdrant Vector  │
                  │  Store (local)  │
                  └────────┬────────┘
                           │
                  ┌────────▼────────┐
                  │  Ollama LLM     │
                  │  (llama3.2)     │
                  └─────────────────┘
```

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| **Backend API** | FastAPI + Uvicorn |
| **Frontend** | Streamlit |
| **Vector Database** | Qdrant (local file storage, no Docker) |
| **Embeddings** | BAAI/bge-base-en-v1.5 (768-dim) |
| **LLM** | Ollama (llama3.2) |
| **Image Understanding** | LLaVA-Next via Ollama (multimodal vision-language model) |
| **OCR** | Tesseract via pytesseract |
| **Audio Transcription** | faster-whisper (small model) |
| **Document Parsing** | unstructured (PDF, DOCX, etc.) |
| **Text Chunking** | LangChain RecursiveCharacterTextSplitter |

---

## Project Structure

```
MultiModel RAG System/
├── app/
│   ├── __init__.py
│   ├── config.py                  # Environment config loader
│   ├── main.py                    # FastAPI app and endpoints
│   ├── Ingestion/
│   │   ├── __init__.py
│   │   ├── doc_ingest.py          # Document parsing + chunking
│   │   ├── image_ingest.py        # LLaVA vision + OCR
│   │   └── video_ingest.py        # Whisper transcription + keyframe OCR
│   ├── embeddings/
│   │   ├── __init__.py
│   │   └── text_embedding.py      # Sentence transformer embeddings
│   ├── llm/
│   │   ├── __init__.py
│   │   └── generator.py           # Ollama LLM answer generation
│   ├── retrieval/
│   │   ├── __init__.py
│   │   └── retriever.py           # Qdrant search + source management
│   └── vectorstore/
│       ├── __init__.py
│       └── qdrant_client.py       # Qdrant collection management
├── streamlit_app.py               # Streamlit chat frontend
├── requirements.txt               # Python dependencies
├── .env                           # Configuration (ports, models, paths)
└── README.md
```

---

## Prerequisites

- **Python 3.11+**
- **Ollama** — Install from [ollama.com](https://ollama.com) and pull the required models:
  ```bash
  ollama pull llama3.2
  ollama pull llava
  ```
- **Tesseract OCR** — Required for image/video text extraction:
  ```bash
  # macOS
  brew install tesseract

  # Ubuntu/Debian
  sudo apt install tesseract-ocr
  ```
- **FFmpeg** — Required for video processing:
  ```bash
  # macOS
  brew install ffmpeg

  # Ubuntu/Debian
  sudo apt install ffmpeg
  ```

---

## Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd "MultiModel RAG System"
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv myenv
   source myenv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment** — Edit `.env` if needed:
   ```env
   QDRANT_PATH=./qdrant_data
   QDRANT_COLLECTION_NAME=multimodel_rag
   EMBEDDING_MODEL=BAAI/bge-base-en-v1.5
   OLLAMA_HOST=http://localhost:11434/api/generate
   OLLAMA_CHAT_URL=http://localhost:11434/api/chat
   OLLAMA_MODEL=llama3.2
   VISION_MODEL=llava
   WHISPER_MODEL=small
   UPLOAD_DIR=uploads
   ```

---

## Running the Application

You need **two terminals**:

**Terminal 1 — FastAPI Backend**
```bash
source myenv/bin/activate
uvicorn app.main:app --reload
```
The API starts at `http://localhost:8000`. First run downloads the embedding model (~400MB).

**Terminal 2 — Streamlit Frontend**
```bash
source myenv/bin/activate
streamlit run streamlit_app.py
```
Opens the UI at `http://localhost:8501`.

Make sure **Ollama is running** in the background (`ollama serve` or the Ollama desktop app).

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Health check |
| `GET` | `/sources` | List all uploaded sources grouped by type |
| `POST` | `/upload/document` | Upload a document (multipart form) |
| `POST` | `/upload/image` | Upload an image (multipart form) |
| `POST` | `/upload/video` | Upload a video (multipart form) |
| `POST` | `/ask` | Ask a question (JSON: `question`, `source?`, `content_type?`) |
| `POST` | `/delete_source` | Remove a source and its vectors (JSON: `source`) |

---

## How It Works

### Ingestion Pipeline

1. **Documents** — Parsed using `unstructured` (supports PDF, DOCX, TXT, etc.), split into 1000-char chunks with 200-char overlap, each chunk embedded and stored in Qdrant.

2. **Images** — LLaVA (a multimodal vision-language model running via Ollama) analyzes the image and generates a detailed description including objects, layout, text, and meaning. Tesseract OCR supplements this by extracting exact text from diagrams, charts, and screenshots. The combined analysis is embedded and stored.

3. **Videos** — If the video has audio, Whisper transcribes the speech. Additionally, keyframes are extracted every 5 seconds and OCR reads on-screen text. Both audio transcript and screen text are combined, chunked, and stored. This handles both narrated videos and silent screen recordings.

### Retrieval & Generation

1. User's question is embedded using the same BGE model.
2. Qdrant performs cosine similarity search to find the top-5 most relevant chunks.
3. Optional filtering by source file or content type (document/image/video).
4. Retrieved chunks are passed as context to the Ollama LLM.
5. The LLM generates an answer grounded in the retrieved context.

---

## Configuration Options

| Environment Variable | Default | Description |
|---------------------|---------|-------------|
| `QDRANT_PATH` | `./qdrant_data` | Local path for Qdrant storage |
| `QDRANT_COLLECTION_NAME` | `multimodel_rag` | Qdrant collection name |
| `EMBEDDING_MODEL` | `BAAI/bge-base-en-v1.5` | Sentence transformer model |
| `OLLAMA_HOST` | `http://localhost:11434/api/generate` | Ollama generate API URL |
| `OLLAMA_CHAT_URL` | `http://localhost:11434/api/chat` | Ollama chat API URL (used by LLaVA) |
| `OLLAMA_MODEL` | `llama3.2` | Ollama text model name |
| `VISION_MODEL` | `llava` | Ollama vision model for image analysis |
| `WHISPER_MODEL` | `small` | Whisper model size (`tiny`, `base`, `small`, `medium`, `large`) |
| `UPLOAD_DIR` | `uploads` | Directory for uploaded files |

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError: No module named '_lzma'` | Your Python was built without lzma. Reinstall Python with `brew install xz && pyenv install 3.11.8` |
| `404 for Ollama` | Wrong model name. Check with `ollama list` and update `OLLAMA_MODEL` in `.env` |
| Video upload fails with "no audio track" | The video is a silent screen recording — this is handled automatically via keyframe OCR |
| Slow first startup | Models are downloading (~1.5GB). Subsequent starts use cached models |
| Qdrant "already accessed" error | Another process is using the database. Stop all Python processes and retry |

---

## License

This project is for educational and personal use.
