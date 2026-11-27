from __future__ import annotations

import json
import re
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "Data"
UNANSWERED_LOG_FILE = DEFAULT_DATA_DIR / "unanswered_queries.json"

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
        re.compile(
            r"\b(bao nhiêu\s+(tín chỉ|tc)|số tín chỉ|tích lũy\s+(bao nhiêu|mấy)\s*(tín chỉ|tc)?|ra trường\s*(cần|bao nhiêu)\s*(tín chỉ|tc)?)\b",
            re.IGNORECASE,
        ),
        re.compile(r"\b(tín chỉ|tc|tích lũy)\b", re.IGNORECASE),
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

MULTI_COHORT_TOPIC_RE = re.compile(
    r"\b(tín chỉ|tc|tích lũy|điều kiện|tốt nghiệp|chương trình đào tạo|chuẩn đầu ra|ra trường)\b",
    re.IGNORECASE,
)

EXPLICIT_COHORT_RE = re.compile(
    r"\b(khóa\s*20\d{2}|khoa\s*20\d{2}|202[0-9]|k2[0-9])\b",
    re.IGNORECASE,
)

MAJOR_ALIAS_GROUPS: list[list[str]] = [
    ["công nghệ thông tin", "cntt"],
    ["ngôn ngữ hàn quốc", "ngôn ngữ hàn", "nnh"],
    ["ngôn ngữ anh", "nna"],
    ["ngôn ngữ nhật", "nnn"],
    ["kinh doanh quốc tế", "kdqt"],
    ["luật kinh tế", "lkt"],
    ["quản trị kinh doanh", "qtkd"],
    ["thương mại điện tử", "tmđt", "tmdt"],
    ["trí tuệ nhân tạo", "ttnt", "ai"],
]

MULTI_COHORT_MAJORS: dict[str, dict[str, Any]] = {
    "Công nghệ thông tin": {
        "aliases": ["công nghệ thông tin", "cntt"],
        "cohorts": [
            {
                "label": "CNTT - Khóa 2023",
                "credit_query": "Số tín chỉ ngành Công nghệ thông tin khóa 2023 là bao nhiêu?",
                "grad_query": "Điều kiện tốt nghiệp ngành Công nghệ thông tin khóa 2023?",
            },
            {
                "label": "CNTT - Khóa 2025",
                "credit_query": "Số tín chỉ ngành Công nghệ thông tin khóa 2025 là bao nhiêu?",
                "grad_query": "Điều kiện tốt nghiệp ngành Công nghệ thông tin khóa 2025?",
            },
        ],
    },
    "Ngôn ngữ Hàn": {
        "aliases": ["ngôn ngữ hàn quốc", "ngôn ngữ hàn", "nnh"],
        "cohorts": [
            {
                "label": "Ngôn ngữ Hàn - Khóa 2023",
                "credit_query": "Số tín chỉ ngành Ngôn ngữ Hàn khóa 2023 là bao nhiêu?",
                "grad_query": "Điều kiện tốt nghiệp ngành Ngôn ngữ Hàn khóa 2023?",
            },
            {
                "label": "Ngôn ngữ Hàn - Khóa 2025",
                "credit_query": "Số tín chỉ ngành Ngôn ngữ Hàn khóa 2025 là bao nhiêu?",
                "grad_query": "Điều kiện tốt nghiệp ngành Ngôn ngữ Hàn khóa 2025?",
            },
        ],
    },
}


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


def check_multi_cohort_major_query(query: str) -> dict[str, Any] | None:
    """Hỏi lại khóa nếu câu hỏi nhắc đến ngành có >= 2 khóa nhưng chưa nêu rõ khóa."""
    q_clean = re.sub(r"\s+", " ", query.strip().lower())
    if not q_clean or EXPLICIT_COHORT_RE.search(q_clean):
        return None
    if not MULTI_COHORT_TOPIC_RE.search(q_clean):
        return None

    asks_credit = bool(re.search(r"\b(tín chỉ|tc|tích lũy)\b", q_clean))

    for major_title, cfg in MULTI_COHORT_MAJORS.items():
        aliases = cfg.get("aliases", [])
        cohorts = cfg.get("cohorts", [])
        if len(cohorts) < 2:
            continue

        matched = any(
            re.search(rf"(?<![0-9a-zà-ỹ_]){re.escape(alias.lower())}(?![0-9a-zà-ỹ_])", q_clean)
            for alias in aliases
        )
        if matched:
            topic_label = "số tín chỉ" if asks_credit else "thông tin"
            suggestions = [
                {
                    "label": c["label"],
                    "query": c["credit_query"] if asks_credit else c["grad_query"],
                }
                for c in cohorts
            ]
            return {
                "status": "clarification",
                "clarification_needed": True,
                "answer": (
                    f"Ngành **{major_title}** hiện có dữ liệu của nhiều khóa. "
                    f"Bạn đang hỏi {topic_label} của **khóa nào**?"
                ),
                "sources": [],
                "top_score": 0.0,
                "suggestions": suggestions,
            }

    return None


def expand_query(query: str) -> str:
    """Chuẩn hóa và mở rộng câu hỏi của sinh viên."""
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

    asks_credit_not_fee = (
        re.search(r"\b(tín chỉ|tc|tích lũy|ra trường)\b", cleaned)
        and not re.search(r"\b(học phí|hp|tiền|đồng|vnđ|triệu|đóng)\b", cleaned)
    )
    if asks_credit_not_fee:
        expanded_str = (
            f"{expanded_str} điều kiện tốt nghiệp tổng số tín chỉ tích lũy chương trình đào tạo"
        ).strip()

    no_accent = _strip_accents(cleaned)
    if no_accent != cleaned and len(no_accent) <= 120:
        return f"{expanded_str} {no_accent}".strip()

    return expanded_str


def _extract_query_major_group(q_lower: str) -> list[str] | None:
    for group in MAJOR_ALIAS_GROUPS:
        if any(
            re.search(rf"(?<![0-9a-zà-ỹ_]){re.escape(alias.lower())}(?![0-9a-zà-ỹ_])", q_lower)
            for alias in group
        ):
            return group
    return None


def _extract_query_cohort_year(q_lower: str) -> str | None:
    match = re.search(r"\b(?:khóa|khoa|k)?\s*(20\d{2})\b", q_lower)
    if match:
        return match.group(1)
    k_match = re.search(r"\bk(\d{2})\b", q_lower)
    if k_match:
        return f"20{k_match.group(1)}"
    return None


def _rank_results_by_major_cohort(query: str, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ưu tiên các kết quả khớp đúng tên ngành và năm khóa khi câu hỏi có nêu rõ."""
    if len(results) <= 1:
        return results

    q_lower = re.sub(r"\s+", " ", query.strip().lower())
    major_group = _extract_query_major_group(q_lower)
    cohort_year = _extract_query_cohort_year(q_lower)

    if not major_group and not cohort_year:
        return results

    def _match_bonus(item: dict[str, Any]) -> float:
        haystack = f"{item.get('source', '')} {item.get('text', '')}".lower()
        haystack_no_accent = _strip_accents(haystack)
        bonus = 0.0

        if major_group:
            major_ok = any(
                re.search(rf"(?<![0-9a-zà-ỹ_]){re.escape(a.lower())}(?![0-9a-zà-ỹ_])", haystack)
                or re.search(
                    rf"(?<![0-9a-zà-ỹ_]){re.escape(_strip_accents(a.lower()))}(?![0-9a-zà-ỹ_])",
                    haystack_no_accent,
                )
                for a in major_group
            )
            bonus += 0.25 if major_ok else -0.20

        if cohort_year:
            cohort_ok = bool(re.search(rf"(?<!\d){re.escape(cohort_year)}(?!\d)", haystack))
            bonus += 0.20 if cohort_ok else -0.15

        return bonus

    scored_items = []
    for idx, item in enumerate(results):
        base_score = float(item.get("hybrid_score", 0.0))
        adj_score = base_score + _match_bonus(item)
        scored_items.append((adj_score, -idx, item))

    scored_items.sort(key=lambda t: (t[0], t[1]), reverse=True)
    return [t[2] for t in scored_items]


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
    return len(cleaned) < 220 or (len(cleaned) < 280 and cleaned.endswith(":"))


def _chunk_to_dict(chunk_obj: Any) -> dict[str, Any]:
    if isinstance(chunk_obj, dict):
        return dict(chunk_obj)
    return {
        "chunk_id": getattr(chunk_obj, "chunk_id", ""),
        "source": getattr(chunk_obj, "source", ""),
        "text": getattr(chunk_obj, "text", ""),
        "hybrid_score": 0.0,
        "bm25_score": 0.0,
        "vector_score": 0.0,
    }


def _read_full_source_text(top_src: str, data_dir: Path | None = None) -> str:
    top_name = Path(top_src).name if top_src else ""
    if not top_name:
        return ""
    candidate_dirs = [d for d in [data_dir, DEFAULT_DATA_DIR, Path("Data")] if d is not None]
    for base_dir in candidate_dirs:
        src_path = base_dir / top_name
        if src_path.is_file():
            try:
                content = src_path.read_text(encoding="utf-8", errors="ignore").strip()
                if content:
                    return content
            except Exception:
                pass
    return ""


def _find_companion_chunk(
    top_src: str,
    top_id: str,
    ranked_results: list[dict[str, Any]],
    all_chunks: list[Any] | None = None,
    data_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Tìm chunk nội dung cùng nguồn khi chunk đứng đầu chỉ là tiêu đề ngắn."""
    top_name = Path(top_src).name if top_src else ""

    for cand in ranked_results[1:]:
        cand_src = str(cand.get("source", ""))
        if (cand_src == top_src or (top_name and Path(cand_src).name == top_name)) and str(
            cand.get("chunk_id", "")
        ) != top_id:
            if str(cand.get("text", "")).strip():
                return cand

    if all_chunks:
        for raw_chunk in all_chunks:
            cand = _chunk_to_dict(raw_chunk)
            cand_src = str(cand.get("source", ""))
            if (cand_src == top_src or (top_name and Path(cand_src).name == top_name)) and str(
                cand.get("chunk_id", "")
            ) != top_id:
                if str(cand.get("text", "")).strip():
                    return cand

    full_text = _read_full_source_text(top_src=top_src, data_dir=data_dir)
    if full_text:
        return {
            "chunk_id": f"{top_name}#full",
            "source": top_name,
            "text": full_text,
            "hybrid_score": 0.0,
            "bm25_score": 0.0,
            "vector_score": 0.0,
        }

    return None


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
    """Bóc đúng dòng/mệnh đề trọng tâm liên quan đến câu hỏi cụ thể."""
    lines = [ln.strip() for ln in str(text or "").splitlines() if ln.strip()]
    if not lines:
        return ""

    header = lines[0] if len(lines[0]) <= 160 and not answer_re.search(lines[0]) else ""

    for ln in lines:
        if not answer_re.search(ln):
            continue

        for sep in (";", "."):
            parts = [p.strip() for p in ln.split(sep) if p.strip()]
            matched = [p for p in parts if answer_re.search(p)]
            if matched and len(" ".join(matched)) < len(ln):
                ln = f"{sep} ".join(matched)
                break

        comma_parts = [p.strip() for p in ln.split(",") if p.strip()]
        if len(comma_parts) > 1 and answer_re.search(comma_parts[0]):
            ln = comma_parts[0]

        if header:
            return f"{header}\n\n{ln}".strip()
        return ln

    return ""


def format_grounded_answer(
    query: str,
    results: list[dict[str, Any]],
    min_hybrid_score: float = 0.50,
    min_vector_score: float = 0.68,
    expanded_query: str | None = None,
    log_unanswered: bool = True,
    all_chunks: list[Any] | None = None,
    data_dir: Path | None = None,
) -> dict[str, Any]:
    """
    Tổng hợp câu trả lời bám ngữ cảnh từ kết quả của HybridRetriever.
    Trả về dict gồm: status ('ok' | 'low_confidence' | 'empty' | 'clarification'), answer, sources, top_score, suggestions.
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
            "suggestions": [],
        }

    cohort_clarification = check_multi_cohort_major_query(query)
    if cohort_clarification is not None:
        return cohort_clarification

    ranked_results = _rank_results_by_major_cohort(query, results)
    top = ranked_results[0]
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
            "suggestions": [],
        }

    focused_re = _match_focused_answer_re(query)
    top_text = str(top.get("text", "")).strip()
    top_src = str(top.get("source", ""))
    top_id = str(top.get("chunk_id", ""))
    effective_data_dir = data_dir or DEFAULT_DATA_DIR

    full_src_text = _read_full_source_text(top_src=top_src, data_dir=effective_data_dir)
    if full_src_text and len(full_src_text) > len(top_text):
        top = dict(top)
        top["text"] = full_src_text
        top_text = full_src_text
    elif _is_short_header_chunk(top_text):
        companion = _find_companion_chunk(
            top_src=top_src,
            top_id=top_id,
            ranked_results=ranked_results,
            all_chunks=all_chunks,
            data_dir=effective_data_dir,
        )
        if companion is not None and str(companion.get("text", "")).strip():
            comp_text = str(companion.get("text", "")).strip()
            combined = top_text if comp_text.startswith(top_text) else f"{top_text}\n\n{comp_text}".strip()
            top = dict(top)
            top["text"] = combined
            top_text = combined

    text = str(top.get("text", "")).strip()
    if focused_re:
        excerpt = _extract_focused_excerpt(text, focused_re)
        if excerpt:
            text = excerpt

    src = str(top.get("source", "Tài liệu HUFLIT")).strip()
    sources_ordered = [src] if src else []
    source_line = f"\n\n*Nguồn tham khảo:* {', '.join(sources_ordered)}" if sources_ordered else ""
    final_answer = text + source_line

    return {
        "status": "ok",
        "answer": final_answer,
        "sources": sources_ordered,
        "top_score": top_score,
        "suggestions": [],
    }


