from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np

try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # Cho phép chạy fallback BM25 nếu chưa cài sentence-transformers
    SentenceTransformer = None


DATA_DIR = Path("Data")
INDEX_FILE = DATA_DIR / "hybrid_index.npz"
META_FILE = DATA_DIR / "hybrid_meta.json"
DEFAULT_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@dataclass
class ChunkRecord:
    chunk_id: str
    source: str
    title: str
    text: str


def tokenize(text: str) -> list[str]:
    """Tách từ cơ bản phục vụ BM25 (giữ chữ, số và một số ký tự đặc thù)."""
    cleaned = text.lower()
    return re.findall(
        r"[0-9a-zA-Zàáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ_]+",
        cleaned,
    )


def split_into_chunks(
    content: str,
    source_name: str,
    max_chars: int = 700,
    min_standalone_chars: int = 160,
) -> list[ChunkRecord]:
    """Chia văn bản thành các chunk gọn gàng, tránh để dòng tiêu đề/đoạn quá ngắn đứng lẻ."""
    raw_blocks = [b.strip() for b in re.split(r"\n\s*\n", content) if b.strip()]
    chunks: list[str] = []

    buffer = ""
    for block in raw_blocks:
        if not buffer:
            buffer = block
            continue

        candidate = f"{buffer}\n\n{block}".strip()
        # Nếu buffer hiện tại quá ngắn (thường là tiêu đề/mở đầu) thì ưu tiên giữ cùng block kế tiếp
        if len(buffer) < min_standalone_chars and len(candidate) <= int(max_chars * 1.4):
            buffer = candidate
            continue

        if len(candidate) <= max_chars:
            buffer = candidate
        else:
            chunks.append(buffer)
            if len(block) > max_chars:
                lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
                sub_buf = ""
                for ln in lines:
                    sub_cand = f"{sub_buf}\n{ln}".strip() if sub_buf else ln
                    if len(sub_cand) <= max_chars:
                        sub_buf = sub_cand
                    else:
                        if sub_buf:
                            chunks.append(sub_buf)
                        sub_buf = ln
                buffer = sub_buf
            else:
                buffer = block

    if buffer:
        if (
            chunks
            and len(buffer) < min_standalone_chars
            and len(f"{chunks[-1]}\n\n{buffer}") <= int(max_chars * 1.3)
        ):
            chunks[-1] = f"{chunks[-1]}\n\n{buffer}".strip()
        else:
            chunks.append(buffer)

    records: list[ChunkRecord] = []
    for idx, ch_text in enumerate(chunks):
        first_line = ch_text.splitlines()[0].strip()
        title = first_line[:90] if len(first_line) <= 90 else first_line[:87] + "..."
        chunk_id = f"{source_name}::chunk_{idx}"
        records.append(
            ChunkRecord(
                chunk_id=chunk_id,
                source=source_name,
                title=title,
                text=ch_text,
            )
        )
    return records


def load_chunks(data_dir: Path = DATA_DIR) -> list[ChunkRecord]:
    """Nạp toàn bộ tài liệu .txt trong thư mục dữ liệu và tạo danh sách chunk."""
    if not data_dir.exists():
        return []

    all_records: list[ChunkRecord] = []
    for file_path in sorted(data_dir.glob("*.txt")):
        content = file_path.read_text(encoding="utf-8", errors="ignore").strip()
        if not content:
            continue
        all_records.extend(split_into_chunks(content, source_name=file_path.name))
    return all_records


def _compute_corpus_fingerprint(chunks: list[ChunkRecord], model_name: str) -> str:
    """Tạo mã băm để biết dữ liệu tài liệu hoặc model có thay đổi hay không."""
    hasher = hashlib.sha256()
    hasher.update(model_name.encode("utf-8"))
    for c in chunks:
        hasher.update(c.chunk_id.encode("utf-8"))
        hasher.update(c.text.encode("utf-8"))
    return hasher.hexdigest()


class HybridRetriever:
    """Bộ truy xuất lai kết hợp BM25 (từ khóa) và Vector Embedding (ngữ nghĩa)."""

    def __init__(
        self,
        chunks: list[ChunkRecord],
        model_name: str = DEFAULT_MODEL_NAME,
        index_file: Path = INDEX_FILE,
        meta_file: Path = META_FILE,
    ) -> None:
        self.chunks = chunks
        self.model_name = model_name
        self.index_file = index_file
        self.meta_file = meta_file

        self.tokenized_docs: list[list[str]] = [tokenize(c.text) for c in chunks]
        self.doc_lens: list[int] = [len(tokens) for tokens in self.tokenized_docs]
        self.avg_dl: float = (sum(self.doc_lens) / len(self.doc_lens)) if self.doc_lens else 1.0
        self.df: dict[str, int] = {}
        for tokens in self.tokenized_docs:
            for term in set(tokens):
                self.df[term] = self.df.get(term, 0) + 1

        self._model: Any = None
        self.embeddings: np.ndarray | None = None
        self._prepare_embeddings()

    def _get_model(self) -> Any:
        if SentenceTransformer is None:
            return None
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def _prepare_embeddings(self) -> None:
        """Tải embedding đã lưu nếu khớp fingerprint; nếu chưa có thì tính mới và lưu lại."""
        if not self.chunks:
            self.embeddings = None
            return

        fingerprint = _compute_corpus_fingerprint(self.chunks, self.model_name)

        if self.index_file.exists() and self.meta_file.exists():
            try:
                meta = json.loads(self.meta_file.read_text(encoding="utf-8"))
                if meta.get("fingerprint") == fingerprint and meta.get("count") == len(self.chunks):
                    npz_data = np.load(self.index_file)
                    emb = npz_data["embeddings"]
                    if emb.shape[0] == len(self.chunks):
                        self.embeddings = emb.astype(np.float32)
                        return
            except Exception:
                pass

        model = self._get_model()
        if model is None:
            self.embeddings = None
            return

        texts = [f"{c.title}\n{c.text}" for c in self.chunks]
        emb = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        self.embeddings = np.asarray(emb, dtype=np.float32)

        self.index_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.index_file, embeddings=self.embeddings)
        self.meta_file.write_text(
            json.dumps(
                {
                    "fingerprint": fingerprint,
                    "model_name": self.model_name,
                    "count": len(self.chunks),
                    "chunks": [asdict(c) for c in self.chunks],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    def _bm25_scores(self, query: str, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        n_docs = len(self.chunks)
        scores = np.zeros(n_docs, dtype=np.float32)
        if n_docs == 0:
            return scores

        q_terms = tokenize(query)
        if not q_terms:
            return scores

        for i, doc_tokens in enumerate(self.tokenized_docs):
            if not doc_tokens:
                continue
            tf_map: dict[str, int] = {}
            for tok in doc_tokens:
                tf_map[tok] = tf_map.get(tok, 0) + 1

            dl = self.doc_lens[i]
            score = 0.0
            for term in q_terms:
                df_t = self.df.get(term, 0)
                if df_t == 0:
                    continue
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                idf = math.log((n_docs - df_t + 0.5) / (df_t + 0.5) + 1.0)
                denom = tf + k1 * (1.0 - b + b * (dl / max(self.avg_dl, 1e-6)))
                score += idf * ((tf * (k1 + 1.0)) / denom)
            scores[i] = score

        return scores

    def _vector_scores(self, query: str) -> np.ndarray:
        n_docs = len(self.chunks)
        if n_docs == 0 or self.embeddings is None:
            return np.zeros(n_docs, dtype=np.float32)

        model = self._get_model()
        if model is None:
            return np.zeros(n_docs, dtype=np.float32)

        q_emb = model.encode([query], normalize_embeddings=True, show_progress_bar=False)
        q_vec = np.asarray(q_emb[0], dtype=np.float32)
        sims = np.dot(self.embeddings, q_vec)
        return np.clip((sims + 1.0) / 2.0, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _minmax_normalize(arr: np.ndarray) -> np.ndarray:
        if arr.size == 0:
            return arr
        min_val = float(np.min(arr))
        max_val = float(np.max(arr))
        if math.isclose(max_val, min_val):
            return np.zeros_like(arr, dtype=np.float32)
        return ((arr - min_val) / (max_val - min_val)).astype(np.float32)

    def search(
        self,
        query: str,
        top_k: int = 3,
        alpha: float = 0.55,
    ) -> list[dict[str, Any]]:
        """
        Trả về danh sách top_k đoạn khớp nhất kèm điểm hybrid, BM25 và vector.
        alpha: trọng số cho điểm ngữ nghĩa (vector); (1 - alpha) cho BM25.
        """
        if not self.chunks or not query.strip():
            return []

        bm25_raw = self._bm25_scores(query)
        vec_raw = self._vector_scores(query)

        has_vec = self.embeddings is not None and float(np.sum(vec_raw)) > 0.0
        effective_alpha = alpha if has_vec else 0.0

        bm25_norm = self._minmax_normalize(bm25_raw)
        vec_norm = self._minmax_normalize(vec_raw) if has_vec else np.zeros_like(bm25_norm)

        hybrid_scores = effective_alpha * vec_norm + (1.0 - effective_alpha) * bm25_norm
        ranked_indices = np.argsort(-hybrid_scores)[:top_k]

        results: list[dict[str, Any]] = []
        for idx in ranked_indices:
            i = int(idx)
            rec = self.chunks[i]
            results.append(
                {
                    "chunk_id": rec.chunk_id,
                    "source": rec.source,
                    "title": rec.title,
                    "text": rec.text,
                    "hybrid_score": float(hybrid_scores[i]),
                    "bm25_score": float(bm25_raw[i]),
                    "vector_score": float(vec_raw[i]),
                }
            )
        return results


