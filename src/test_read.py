from pathlib import Path

# Xác định thư mục gốc dự án (cha của thư mục src) và thư mục Data
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "Data"


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    """Chia văn bản dài thành các đoạn có chồng lấn nhẹ để giữ ngữ cảnh."""
    cleaned = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    if not cleaned:
        return []

    chunks = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(cleaned):
        end = start + chunk_size
        chunks.append(cleaned[start:end])
        start += step
    return chunks


def load_and_preview_data(data_dir: Path) -> list[dict]:
    """Đọc toàn bộ file .txt trong Data và tạo danh sách chunk kèm metadata."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục: {data_dir}")

    txt_files = sorted(data_dir.glob("*.txt"))
    records = []

    for file_path in txt_files:
        raw_text = file_path.read_text(encoding="utf-8")
        chunks = chunk_text(raw_text)

        for idx, content in enumerate(chunks, start=1):
            records.append(
                {
                    "chunk_id": f"{file_path.stem}_{idx}",
                    "source": file_path.name,
                    "char_count": len(content),
                    "content": content,
                }
            )

    return records


if __name__ == "__main__":
    all_chunks = load_and_preview_data(DATA_DIR)
    print(f"Tổng số file .txt đọc được: {len({r['source'] for r in all_chunks})}")
    print(f"Tổng số đoạn (chunks) tạo ra: {len(all_chunks)}\n")

    if all_chunks:
        sample = all_chunks[0]
        print("--- Mẫu chunk đầu tiên ---")
        print(f"ID: {sample['chunk_id']} | Nguồn: {sample['source']} | Độ dài: {sample['char_count']} ký tự")
        print(sample["content"][:250] + ("..." if len(sample["content"]) > 250 else ""))


