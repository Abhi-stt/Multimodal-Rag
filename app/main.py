import logging
import shutil
import os

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.config import UPLOAD_DIR
from app.vectorstore import ensure_vector_store
from app.Ingestion.doc_ingest import ingest_documents
from app.Ingestion.image_ingest import ingest_image
from app.Ingestion.video_ingest import ingest_video
from app.retrieval.retriever import retrieve, get_all_sources, delete_source
from app.benchmarks.upload_reports import run_reports_after_upload

from app.llm.generator import generate_answer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="MultiModel RAG System")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs(UPLOAD_DIR, exist_ok=True)


@app.on_event("startup")
async def startup_event():
    try:
        ensure_vector_store()
        logger.info("Vector store ready.")
    except Exception as e:
        logger.error(f"Failed to init vector store: {e}")


class AskRequest(BaseModel):
    question: str
    content_type: str | None = None
    source: str | None = None


class DeleteRequest(BaseModel):
    source: str


@app.get("/health")
async def health_check():
    return {"status": "ok"}


@app.get("/sources")
async def list_sources():
    try:
        sources = get_all_sources()
        return sources
    except Exception as e:
        logger.error(f"Failed to fetch sources: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/delete_source")
async def remove_source(request: DeleteRequest):
    try:
        deleted = delete_source(request.source)
        return {"status": "Source deleted", "points_removed": deleted}
    except Exception as e:
        logger.error(f"Delete source failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload/document")
async def upload_document(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    try:
        path = os.path.join(UPLOAD_DIR, file.filename)
        with open(path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        chunks = ingest_documents(path, file.filename)
        background_tasks.add_task(run_reports_after_upload)
        return {"status": "Document uploaded successfully", "chunks": chunks}
    except Exception as e:
        logger.error(f"Document upload failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload/image")
async def upload_image(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    try:
        path = os.path.join(UPLOAD_DIR, file.filename)
        with open(path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        caption = ingest_image(path)
        background_tasks.add_task(run_reports_after_upload)
        return {"status": "Image uploaded successfully", "caption": caption}
    except Exception as e:
        logger.error(f"Image upload failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload/video")
async def upload_video(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    try:
        path = os.path.join(UPLOAD_DIR, file.filename)
        with open(path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        transcript = ingest_video(path)
        background_tasks.add_task(run_reports_after_upload)
        return {"status": "Video uploaded successfully", "transcript_length": len(transcript)}
    except Exception as e:
        logger.error(f"Video upload failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ask")
async def ask(request: AskRequest):
    try:
        results = retrieve(
            request.question,
            content_type=request.content_type,
            source=request.source,
        )
        if not results:
            raise HTTPException(status_code=404, detail="No relevant context found.")
        context = "\n".join([r["text"] for r in results])
        answer = generate_answer(context, request.question)
        return {"answer": answer, "sources": len(results)}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Ask failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
