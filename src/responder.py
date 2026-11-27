from __future__ import annotations

import json
import re
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any


UNANSWERED_LOG_FILE = Path("Data/unanswered_queries.json")

ABBREVIATIONS: dict[str, str] = {
    "hp": "học phí",
    "tn": "tốt nghiệp",
    "đrl": "điểm rèn luyện",
    "drl": "điểm rèn luyện",
    "cs": "cơ sở",
    "hk": "học kỳ",
    "tc": "tín chỉ",
    "K": "khóa",
    "sv": "sinh viên",
    "svh": "sư vạn hạnh",
    "hm": "hóc môn",
    "cntt": "công nghệ thông tin",
    "ttnt": "trí tuệ nhân tạo",
    "AI": "trí tuệ nhân tạo",
    "ai": "trí tuệ nhân tạo",
    "tmđt": "thương mại điện tử",
    "tmdt": "thương mại điện tử",
    "qtkd": "quản trị kinh doanh",
    "qtks": "quản trị khách sạn",
    "qtdvdlvlh": "quản trị dịch vụ du lịch và lữ hành",
    "kt": "kế toán",
    "lvqlccc": "Logistics và quản lý chuỗi cung ứng",
    "qhcc": "quan hệ công chúng",
    "kdqt": "kinh doanh quốc tế",
    "lkt": "luật kinh tế",
    "nna": "ngôn ngữ anh",
    "nnh": "ngôn ngữ hàn",
    "nnn": "ngôn ngữ nhật",
    "đttx": "đào tạo từ xa",
    "dttx": "đào tạo từ xa",
}

FILLER_WORDS = {
    "cho",
    "em",
    "mình",
    "tôi",
    "hỏi",
    "nhé",
    "nha",
    "ạ",
    "ơi",
    "vậy",
    "thì",
    "là",
    "sao",
    "làm sao",
    "như thế nào",
    "cái này",
    "với",
    "có",
    "được",
    "không",
    "ko",
    "k",
}

VIETNAMESE_VOWELS_RE = re.compile(
    r"[aàáạảãâầấậẩẫăằắặẳẵeéẹẻẽêềếệểễiíịỉĩoóọỏõôồốộổỗơờớợởỡuúụủũưừứựửữyýỵỷỹ]",
    re.IGNORECASE,
)

LONG_CONSONANT_RUN_RE = re.compile(r"[bcdfghjklmnpqrstvwxzđ]{5,}", re.IGNORECASE)

BROAD_QUERY_RE = re.compile(
    r"\b(điều kiện|quy định|quy trình|hướng dẫn|thủ tục|phương pháp|cách tính|xếp loại|các cơ sở|những gì|là gì|chi tiết|tổng quan|nội quy)\b",
    re.IGNORECASE,
)

FOCUSED_PATTERNS: list[tuple[re.Pattern[str], re.Pattern[str]]] = [
    (
        re.compile(r"\b(bao nhiêu\s+(tín chỉ|tc)|số tín chỉ|tích lũy\s+(bao nhiêu|mấy)\s*(tín chỉ|tc)?|ra trường\s*(cần|bao nhiêu)\s*(tín chỉ|tc)?)\b", re.IGNORECASE),
        re.compile(r"\b(tín chỉ|tc|tích lũy|ra trường|tốt nghiệp)\b", re.IGNORECASE),
    ),
    (
        re.compile(r"\b(bao nhiêu\s+(điểm|gpa)|điểm chuẩn|điểm tối thiểu|điểm rèn luyện|toeic)\b", re.IGNORECASE),
        re.compile(r"\b(điểm|gpa|toeic|rèn luyện|đạt)\b", re.IGNORECASE),
    ),
    (
        re.compile(r"\b(khi nào|thời gian nào|hạn chót|thời hạn|bao lâu|mấy giờ|mấy ngày|ngày nào)\b", re.IGNORECASE),
        re.compile(r"\b(thời gian|hạn|ngày|tháng|năm|học kỳ|khóa|giờ|tuần|năm học)\b", re.IGNORECASE),
    ),
    (
        re.compile(r"\b(ở đâu|địa chỉ|cơ sở nào|phòng nào|khu nào|tòa nào)\b", re.IGNORECASE),
        re.compile(r"\b(cơ sở|địa chỉ|phòng|khu|tòa|quận|đường|sư vạn hạnh|hóc môn)\b", re.IGNORECASE),
    ),
    (
        re.compile(r"\b(bao nhiêu\s*(tiền|đồng|hp|học phí)|mức học phí|phí bao nhiêu)\b", re.IGNORECASE),
        re.compile(r"\b(học phí|đồng|vnđ|triệu|miễn|giảm|gia hạn|đóng trễ)\b", re.IGNORECASE),
    ),
]


def _strip_accents(text: str) -> str:
    """Chuyển chuỗi có dấu tiếng Việt sang không dấu để hỗ trợ đối chiếu phụ."""
    normalized = unicodedata.normalize("NFD", text)
    no_marks = "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")
    return no_marks.replace("đ", "d").replace("Đ", "D")


def _is_gibberish_token(tok: str) -> bool:
    """Nhận diện các token gõ phím ngẫu nhiên / chuỗi ký tự vô nghĩa."""
    if tok.isdigit() or tok.lower() in ABBREVIATIONS:
        return False
    if len(tok) >= 6 and not VIETNAMESE_VOWELS_RE.search(tok):
        return True
    if LONG_CONSONANT_RUN_RE.search(tok):
        return True
    if len(tok) >= 9 and not tok.islower() and not tok.istitle():
        return True
    return False


def is_meaningless_query(query: str) -> bool:
    """Kiểm tra chuỗi rác / gõ phím bừa không có cấu trúc từ ngữ bình thường."""
    q = query.strip()
    if not q:
        return True

    words = re.findall(r"[0-9a-zA-ZÀ-ỹđĐ_]+", q)
    if not words:
        return True

    if len(words) == 1:
        w = words[0]
        if w.isdigit():
            return False
        if len(w) >= 6 and not VIETNAMESE_VOWELS_RE.search(w):
            return True
        if len(w) >= 9 and w.isupper():
            return True
        if _is_gibberish_token(w):
            return True
        return False

    gibberish_count = sum(1 for w in words if _is_gibberish_token(w))
    if gibberish_count == len(words):
        return True
    if len(words) <= 3 and gibberish_count >= len(words) - 1:
        return True

    return False


def expand_query(query: str) -> str:
    """
    Chuẩn hóa và mở rộng câu hỏi của sinh viên:
- Giữ nguyên từ gốc để không làm loãng từ khóa cụ thể (số tín chỉ, mã phòng, tên cơ sở...).
- Bung các từ viết tắt đặc thù HUFLIT.
- Lọc bớt từ đệm giao tiếp khi câu đủ dài.
    """
    cleaned = re.sub(r"\s+", " ", query.strip().lower())
    if not cleaned:
        return ""

    tokens = re.findall(
        r"[0-9a-zA-Zàáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ_]+",
        cleaned,
    )
    if not tokens:
        return cleaned

    expanded_parts: list[str] = []
    for tok in tokens:
        expanded_parts.append(tok)
        if tok in ABBREVIATIONS:
            expanded_parts.append(ABBREVIATIONS[tok])

    if len(tokens) >= 4:
        filtered = [w for w in expanded_parts if w not in FILLER_WORDS]
        if filtered:
            expanded_parts = filtered

    expanded_str = " ".join(expanded_parts)
    no_accent = _strip_accents(cleaned)
    if no_accent != cleaned and len(no_accent) <= 120:
        return f"{expanded_str} {no_accent}".strip()

    return expanded_str


def log_unanswered_query(
    query: str,
    expanded_query: str,
    status: str,
    top_score: float,
    log_file: Path = UNANSWERED_LOG_FILE,
) -> None:
    """Lưu lại các câu hỏi chưa tìm thấy hoặc độ khớp thấp để rà soát bổ sung tài liệu."""
    try:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        existing: list[dict[str, Any]] = []
        if log_file.exists():
            raw = json.loads(log_file.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                existing = raw

        existing.append(
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "query": query,
                "expanded_query": expanded_query,
                "status": status,
                "top_score": round(float(top_score), 4),
            }
        )
        log_file.write_text(
            json.dumps(existing, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass


def _is_short_header_chunk(text: str) -> bool:
    cleaned = text.strip()
    return len(cleaned) < 160 or (len(cleaned) < 220 and cleaned.endswith(":"))


def _match_focused_answer_re(query: str) -> re.Pattern[str] | None:
    """Xác định mẫu câu trả lời trọng tâm nếu câu hỏi đang hỏi một thông tin/chỉ số cụ thể."""
    normalized = re.sub(r"\s+", " ", query.strip().lower())
    for tok, full in ABBREVIATIONS.items():
        if re.search(rf"(?<![0-9a-zà-ỹ_]){re.escape(tok)}(?![0-9a-zà-ỹ_])", normalized):
            normalized = f"{normalized} {full}"

    if BROAD_QUERY_RE.search(normalized) and not re.search(
        r"\b(bao nhiêu|mấy|khi nào|ở đâu)\b", normalized
    ):
        return None

    for q_re, ans_re in FOCUSED_PATTERNS:
        if q_re.search(normalized):
            return ans_re
    return None


def _extract_focused_excerpt(text: str, answer_re: re.Pattern[str]) -> str:
    """Bóc đúng câu/dòng trọng tâm liên quan đến câu hỏi cụ thể từ đoạn văn bản dài."""
    raw_lines = [ln.strip() for ln in str(text or "").splitlines() if ln.strip()]
    if not raw_lines:
        return ""

    units: list[str] = []
    for ln in raw_lines:
        # Tách các câu riêng lẻ nếu một dòng chứa nhiều câu dài
        parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-Ỹ0-9\-*•])", ln) if p.strip()]
        units.extend(parts if len(parts) > 1 else [ln])

    matched_indices = [i for i, u in enumerate(units) if answer_re.search(u)]
    if not matched_indices:
        return ""

    selected_indices: list[int] = []
    # Giữ dòng tiêu đề/ngữ cảnh đầu tiên nếu ngắn để rõ đối tượng (ví dụ ngành/khóa)
    if units and len(units[0]) <= 140 and not units[0].endswith(":") and 0 not in matched_indices:
        selected_indices.append(0)
    elif units and len(units) > 1 and units[0].endswith(":") and len(units[0]) <= 150 and 0 not in matched_indices:
        selected_indices.append(0)

    for idx in matched_indices:
        if idx not in selected_indices:
            selected_indices.append(idx)

    selected_indices.sort()
    excerpt = "\n".join(units[i] for i in selected_indices[:4]).strip()
    if excerpt and len(excerpt) < len(text.strip()):
        return excerpt
    return ""


def format_grounded_answer(
    query: str,
    results: list[dict[str, Any]],
    min_hybrid_score: float = 0.50,
    min_vector_score: float = 0.68,
    expanded_query: str | None = None,
    log_unanswered: bool = True,
) -> dict[str, Any]:
    """
    Tổng hợp câu trả lời bám ngữ cảnh từ kết quả của HybridRetriever.
    Trả về dict gồm: status ('ok' | 'low_confidence' | 'empty'), answer, sources, top_score.
    """
    eff_expanded = expanded_query if expanded_query is not None else expand_query(query)
    try:
        min_score = float(min_hybrid_score)
    except (TypeError, ValueError):
        min_score = 0.50

    if is_meaningless_query(query) or not results:
        if log_unanswered:
            log_unanswered_query(query, eff_expanded, status="empty", top_score=0.0)
        return {
            "status": "empty",
            "answer": (
                "Mình chưa nhận diện được câu hỏi hợp lệ hoặc chưa tìm thấy thông tin phù hợp trong tài liệu HUFLIT. "
                "Bạn thử hỏi rõ hơn (ví dụ: điều kiện tốt nghiệp, gia hạn học phí, tín chỉ, cơ sở/phòng học) nhé."
            ),
            "sources": [],
            "top_score": 0.0,
        }

    top = results[0]
    top_score = float(top.get("hybrid_score", 0.0))
    top_bm25 = float(top.get("bm25_score", 0.0))
    top_vec = float(top.get("vector_score", 0.0))

    has_real_match = (top_bm25 > 0.0) or (top_vec >= float(min_vector_score))

    if not has_real_match or top_score < min_score:
        if log_unanswered:
            log_unanswered_query(query, eff_expanded, status="low_confidence", top_score=top_score)

        return {
            "status": "low_confidence",
            "answer": (
                "Câu hỏi này hiện chưa có thông tin rõ ràng trong kho tài liệu đào tạo của HUFLIT "
                "hoặc nằm ngoài phạm vi tra cứu hiện tại. Bạn thử diễn đạt lại từ khóa chính xác hơn nhé."
            ),
            "sources": [],
            "top_score": top_score,
        }

    focused_re = _match_focused_answer_re(query)
    top_text = str(top.get("text", "")).strip()
    focused_top_excerpt = _extract_focused_excerpt(top_text, focused_re) if focused_re else ""

    if focused_top_excerpt and not _is_short_header_chunk(top_text):
        selected = [top]
    else:
        threshold_keep = max(min_score * 0.85, top_score * 0.78)
        selected = [r for r in results if float(r.get("hybrid_score", 0.0)) >= threshold_keep][:2]
        if not selected:
            selected = [top]

        if _is_short_header_chunk(top_text):
            top_src = str(top.get("source", ""))
            top_id = str(top.get("chunk_id", ""))
            same_src_cand = next(
                (
                    cand
                    for cand in results[1:]
                    if str(cand.get("source", "")) == top_src
                    and str(cand.get("chunk_id", "")) != top_id
                ),
                None,
            )
            if same_src_cand is not None:
                selected = [top, same_src_cand]
            elif len(results) > 1:
                selected = [top, results[1]]

    body_parts: list[str] = []
    sources_ordered: list[str] = []
    for idx, item in enumerate(selected, start=1):
        text = str(item.get("text", "")).strip()
        if focused_re:
            excerpt = _extract_focused_excerpt(text, focused_re)
            if excerpt:
                text = excerpt

        src = str(item.get("source", "Tài liệu HUFLIT")).strip()
        if src not in sources_ordered:
            sources_ordered.append(src)

        if len(selected) == 1:
            body_parts.append(text)
        else:
            body_parts.append(f"**Ý {idx}:**\n{text}")

    source_line = f"\n\n*Nguồn tham khảo:* {', '.join(sources_ordered)}" if sources_ordered else ""
    final_answer = "\n\n".join(body_parts).strip() + source_line

    return {
        "status": "ok",
        "answer": final_answer,
        "sources": sources_ordered,
        "top_score": top_score,
    }


