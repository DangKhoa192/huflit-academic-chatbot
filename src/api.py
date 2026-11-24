from contextlib import asynccontextmanager
from datetime import datetime
import json
from pathlib import Path
import sys
import threading

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from chat import SAMPLE_TOPICS, get_flat_samples
from responder import expand_query, format_grounded_answer
from retriever import HybridRetriever, load_chunks

WEB_INDEX_FILE = CURRENT_DIR / "Web" / "index.html"
WEB_ASSETS_DIR = WEB_INDEX_FILE.parent / "assets"
DATA_DIR = PROJECT_ROOT / "Data"
HISTORY_FILE = DATA_DIR / "chat_history.json"
HISTORY_LOCK = threading.Lock()
STATE: dict = {}


class ChatRequest(BaseModel):
    query: str
    top_k: int = 5


def read_history_items() -> list[dict]:
    with HISTORY_LOCK:
        if not HISTORY_FILE.exists():
            return []
        try:
            data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []


def append_history_item(query: str, answer: str) -> dict:
    item = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "query": query,
        "answer": answer,
    }
    with HISTORY_LOCK:
        HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        existing: list[dict] = []
        if HISTORY_FILE.exists():
            try:
                loaded = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    existing = loaded
            except Exception:
                existing = []
        existing.append(item)
        HISTORY_FILE.write_text(
            json.dumps(existing, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return item


def clear_history_items() -> None:
    with HISTORY_LOCK:
        HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        HISTORY_FILE.write_text("[]", encoding="utf-8")


@asynccontextmanager
async def lifespan(app: FastAPI):
    chunks = load_chunks(DATA_DIR)
    retriever = HybridRetriever(
        chunks,
        index_file=DATA_DIR / "hybrid_index.npz",
        meta_file=DATA_DIR / "hybrid_meta.json",
    )
    STATE["chunks"] = chunks
    STATE["retriever"] = retriever
    yield
    STATE.clear()


app = FastAPI(title="HUFLIT Chatbot API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def serve_web():
    if WEB_INDEX_FILE.exists():
        return FileResponse(WEB_INDEX_FILE)
    return {"message": "HUFLIT Chatbot API is running. Visit /docs for API docs."}


@app.get("/HuflitLogo.png")
def serve_huflit_logo():
    logo_path = WEB_INDEX_FILE.parent / "HuflitLogo.png"
    if logo_path.is_file():
        return FileResponse(logo_path)
    return {"error": "Logo not found"}


@app.get("/assets/{filename:path}")
def serve_asset(filename: str):
    target = (WEB_ASSETS_DIR / filename).resolve()
    if target.is_file() and WEB_ASSETS_DIR.resolve() in target.parents:
        return FileResponse(target)
    return {"error": "Asset not found"}


@app.get("/api/samples")
def api_samples():
    return {
        "topics": SAMPLE_TOPICS,
        "flat_samples": get_flat_samples(),
    }


@app.get("/api/history")
def api_get_history():
    return {"history": read_history_items()}


@app.delete("/api/history")
def api_delete_history():
    clear_history_items()
    return {"status": "cleared", "history": []}


@app.get("/api/stats")
def api_stats():
    chunks = STATE.get("chunks", [])
    retriever: HybridRetriever = STATE["retriever"]
    history = read_history_items()
    sources = sorted({c.source for c in chunks})
    vec_status = (
        "Sẵn sàng (Vector + BM25)"
        if getattr(retriever, "embeddings", None) is not None
        else "Fallback BM25"
    )
    return {
        "total_chunks": len(chunks),
        "total_files": len(sources),
        "retrieval_mode": vec_status,
        "model_name": getattr(retriever, "model_name", "N/A"),
        "history_count": len(history),
    }


@app.post("/api/chat")
def api_chat(req: ChatRequest):
    query = req.query.strip()
    if not query:
        return {
            "status": "empty",
            "answer": "Vui lòng nhập câu hỏi.",
            "sources": [],
            "top_score": 0.0,
        }

    retriever: HybridRetriever = STATE["retriever"]
    expanded = expand_query(query)
    results = retriever.search(expanded, top_k=max(1, min(req.top_k, 10)))
    response = format_grounded_answer(
        query=query,
        results=results,
        expanded_query=expanded,
        log_unanswered=True,
    )
    answer_text = str(response.get("answer", ""))
    append_history_item(query=query, answer=answer_text)
    return response


