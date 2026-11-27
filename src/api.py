from contextlib import asynccontextmanager
from datetime import datetime
import json
from pathlib import Path
import re
import sys
import threading
from typing import Literal, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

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
FEEDBACK_FILE = DATA_DIR / "feedback.json"

HISTORY_LOCK = threading.Lock()
FEEDBACK_LOCK = threading.Lock()
STATE: dict = {}

AMBIGUOUS_CONDITION_QUERIES = {
    "điều kiện",
    "dieu kien",
    "dieukien",
    "điều kiện tốt nghiệp",
    "dieu kien tot nghiep",
    "dieukientotnghiep",
    "điều kiện xét tốt nghiệp",
    "dieu kien xet tot nghiep",
    "dieukienxettotnghiep",
    "điều kiện xét tốt nghiệp ngành",
    "dieu kien xet tot nghiep nganh",
    "dieukienxettotnghiepnganh",
    "điều kiện tốt nghiệp ngành",
    "dieu kien tot nghiep nganh",
    "dieukientotnghiepnganh",
    "điều kiện tốt nghiệp khóa",
    "dieu kien tot nghiep khoa",
    "dieukientotnghiepkhoa",
    "ĐKTNN",
    "DKTNN",
    "đktnn",
    "dktnn",
    "ĐKXTN",
    "DKXTN",
    "đkxtn",
    "dkxtn",
}

GRADUATION_FILE_META: dict[str, tuple[str, str]] = {
    "DieuKienTotNghiepNganhCNTT_2023.txt": (
        "CNTT - Khóa 2023",
        "Điều kiện tốt nghiệp ngành Công nghệ thông tin khóa 2023?",
    ),
    "DieuKienTotNghiepNganhCNTT_2025.txt": (
        "CNTT - Khóa 2025",
        "Điều kiện tốt nghiệp ngành Công nghệ thông tin khóa 2025?",
    ),
    "DieuKienTotNghiepNganhKinhDoanhQT_2023.txt": (
        "Kinh doanh quốc tế - Khóa 2023",
        "Điều kiện tốt nghiệp ngành Kinh doanh quốc tế khóa 2023?",
    ),
    "DieuKienTotNghiepNganhLuatKT_2023.txt": (
        "Luật kinh tế - Khóa 2023",
        "Điều kiện tốt nghiệp ngành Luật kinh tế khóa 2023?",
    ),
    "DieuKienTotNghiepNganhNgonNguHan_2023.txt": (
        "Ngôn ngữ Hàn - Khóa 2023",
        "Điều kiện tốt nghiệp ngành Ngôn ngữ Hàn khóa 2023?",
    ),
    "DieuKienTotNghiepNganhNgonNguHan_2025.txt": (
        "Ngôn ngữ Hàn - Khóa 2025",
        "Điều kiện tốt nghiệp ngành Ngôn ngữ Hàn khóa 2025?",
    ),
    "DieuKienTotNghiepNganhNgonNguNhat_2024.txt": (
        "Ngôn ngữ Nhật - Khóa 2024",
        "Điều kiện tốt nghiệp ngành Ngôn ngữ Nhật khóa 2024?",
    ),
    "DieuKienTotNghiepNganhNNA_2023.txt": (
        "Ngôn ngữ Anh - Khóa 2023",
        "Điều kiện tốt nghiệp ngành Ngôn ngữ Anh khóa 2023?",
    ),
    "DieuKienTotNghiepNganhNNA_DTTX_2025.txt": (
        "Ngôn ngữ Anh (ĐTTX) - Khóa 2025",
        "Điều kiện tốt nghiệp ngành Ngôn ngữ Anh hệ đào tạo từ xa khóa 2025?",
    ),
    "DieuKienTotNghiepNganhQTKD_2023.txt": (
        "Quản trị kinh doanh - Khóa 2023",
        "Điều kiện tốt nghiệp ngành Quản trị kinh doanh khóa 2023?",
    ),
    "DieuKienTotNghiepNganhTMDT_2023.txt": (
        "Thương mại điện tử - Khóa 2023",
        "Điều kiện tốt nghiệp ngành Thương mại điện tử khóa 2023?",
    ),
    "DieuKienTotNghiepNganhTriTueNhanTao_2024.txt": (
        "Trí tuệ nhân tạo - Khóa 2024",
        "Điều kiện tốt nghiệp ngành Trí tuệ nhân tạo khóa 2024?",
    ),
}


def build_graduation_suggestions(data_dir: Path) -> list[dict]:
    suggestions: list[dict] = [
        {
            "label": label,
            "query": prompt_text,
            "source": file_name,
        }
        for file_name, (label, prompt_text) in GRADUATION_FILE_META.items()
    ]
    seen_files: set[str] = set(GRADUATION_FILE_META.keys())

    if data_dir.is_dir():
        for file_path in sorted(data_dir.glob("DieuKienTotNghiep*.txt")):
            if file_path.name in seen_files:
                continue
            match = re.search(r"Nganh([A-Za-z0-9_]+?)(?:_(\d{4}))?$", file_path.stem)
            major_raw = match.group(1) if match else file_path.stem
            cohort = match.group(2) if (match and match.group(2)) else ""
            major_spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", major_raw.replace("_", " ")).strip()
            label = f"{major_spaced}" + (f" - Khóa {cohort}" if cohort else "")
            prompt_text = (
                f"Điều kiện tốt nghiệp ngành {major_spaced}"
                + (f" khóa {cohort}" if cohort else "")
                + "?"
            )
            suggestions.append({
                "label": label,
                "query": prompt_text,
                "source": file_path.name,
            })
            seen_files.add(file_path.name)

    return suggestions


def check_ambiguous_condition(query: str, data_dir: Path) -> Optional[dict]:
    normalized = re.sub(r"\s+", " ", query.strip().lower())
    if normalized not in AMBIGUOUS_CONDITION_QUERIES:
        return None

    suggestions = build_graduation_suggestions(data_dir)
    return {
        "status": "clarification",
        "clarification_needed": True,
        "answer": (
            "Bạn đang muốn hỏi **điều kiện tốt nghiệp của ngành nào và khóa nào**? "
            "Hãy chọn một thẻ gợi ý bên dưới hoặc ghi rõ tên ngành và khóa nhé:"
        ),
        "suggestions": suggestions,
        "sources": [],
        "top_score": 0.0,
    }


class ChatRequest(BaseModel):
    query: str
    top_k: int = 5


class FeedbackRequest(BaseModel):
    message_id: str = Field(..., min_length=1, max_length=120)
    query: str = Field(default="", max_length=1000)
    answer_preview: str = Field(default="", max_length=1000)
    sources: list[str] = Field(default_factory=list)
    rating: Literal["like", "dislike"]
    reason_tag: Optional[str] = Field(default="", max_length=100)
    custom_reason: Optional[str] = Field(default="", max_length=300)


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


def read_feedback_items() -> list[dict]:
    with FEEDBACK_LOCK:
        if not FEEDBACK_FILE.exists():
            return []
        try:
            data = json.loads(FEEDBACK_FILE.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []


def save_feedback_item(req: FeedbackRequest) -> tuple[dict, bool]:
    with FEEDBACK_LOCK:
        FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
        records: list[dict] = []
        if FEEDBACK_FILE.exists():
            try:
                loaded = json.loads(FEEDBACK_FILE.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    records = loaded
            except Exception:
                records = []

        is_dislike = req.rating == "dislike"
        item = {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "message_id": req.message_id.strip(),
            "query": req.query.strip(),
            "answer_preview": req.answer_preview.strip(),
            "sources": req.sources,
            "rating": req.rating,
            "reason_tag": (req.reason_tag or "").strip() if is_dislike else "",
            "custom_reason": (req.custom_reason or "").strip() if is_dislike else "",
        }

        updated = False
        for idx, existing in enumerate(records):
            if existing.get("message_id") == item["message_id"]:
                records[idx] = item
                updated = True
                break

        if not updated:
            records.append(item)

        FEEDBACK_FILE.write_text(
            json.dumps(records, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return item, updated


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
    feedbacks = read_feedback_items()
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
        "feedback_count": len(feedbacks),
        "like_count": sum(1 for x in feedbacks if x.get("rating") == "like"),
        "dislike_count": sum(1 for x in feedbacks if x.get("rating") == "dislike"),
    }


@app.post("/api/feedback")
def api_save_feedback(req: FeedbackRequest):
    item, updated = save_feedback_item(req)
    return {"status": "ok", "updated": updated, "item": item}


@app.get("/api/feedback")
def api_get_feedback():
    items = read_feedback_items()
    return {
        "total": len(items),
        "likes": sum(1 for x in items if x.get("rating") == "like"),
        "dislikes": sum(1 for x in items if x.get("rating") == "dislike"),
        "items": items,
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

    clarification = check_ambiguous_condition(query, DATA_DIR)
    if clarification is not None:
        return clarification

    retriever: HybridRetriever = STATE["retriever"]
    expanded = expand_query(query)
    results = retriever.search(expanded, top_k=max(1, min(req.top_k, 10)))
    response = format_grounded_answer(
        query=query,
        results=results,
        expanded_query=expanded,
        log_unanswered=True,
        all_chunks=STATE.get("chunks"),
        data_dir=DATA_DIR,
    )
    answer_text = str(response.get("answer", ""))
    append_history_item(query=query, answer=answer_text)
    return response


