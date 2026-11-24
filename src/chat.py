from datetime import datetime
import json
from pathlib import Path
import sys

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from retriever import DATA_DIR, HybridRetriever, load_chunks
from responder import expand_query, format_grounded_answer

HISTORY_FILE = Path("Data/chat_history.json")
console = Console()

SAMPLE_TOPICS: dict[str, list[str]] = {
    "Tốt nghiệp CNTT": [
        "Điều kiện tốt nghiệp ngành Công nghệ thông tin HUFLIT là gì?",
        "Cần tích lũy bao nhiêu tín chỉ để xét tốt nghiệp CNTT?",
    ],
    "Gia hạn học phí": [
        "Hướng dẫn gia hạn học phí",
        "Đóng trễ học phí có bị ảnh hưởng gì không?",
    ],
    "Cơ sở / Phòng học": [
        "Các cơ sở học của HUFLIT ở đâu?",
        "Ký hiệu phòng học K, A, B, G và khu Hóc Môn nghĩa là gì?",
    ],
    "Đánh giá kết quả học tập": [
        "Phương pháp đánh giá kết quả học tập ngành CNTT như thế nào?",
        "Cách tính điểm và xếp loại học tập được quy định ra sao?",
    ],
}


def get_flat_samples() -> list[str]:
    """Trả về danh sách phẳng các câu hỏi mẫu theo thứ tự 1..N."""
    samples: list[str] = []
    for questions in SAMPLE_TOPICS.values():
        samples.extend(questions)
    return samples


def print_banner() -> None:
    banner_text = Text.assemble(
        ("CHATBOT TƯ VẤN HỌC TẬP HUFLIT\n", "bold cyan"),
        ("Lệnh nhanh: ", "bold white"),
        ("/samples", "bold green"),
        (" (hoặc ", "dim"),
        ("/help", "bold green"),
        (") • ", "dim"),
        ("1-8", "bold yellow"),
        (" (chọn nhanh câu mẫu) • ", "dim"),
        ("/stats", "bold green"),
        (" • ", "dim"),
        ("/history", "bold green"),
        (" • ", "dim"),
        ("/clear", "bold green"),
        (" • ", "dim"),
        ("exit", "bold red"),
    )
    console.print(Panel(banner_text, border_style="cyan", box=box.ROUNDED, padding=(0, 2)))


def print_help_and_samples() -> None:
    cmd_table = Table(
        title="DANH SÁCH LỆNH HỖ TRỢ",
        box=box.SIMPLE_HEAVY,
        show_header=True,
        header_style="bold magenta",
    )
    cmd_table.add_column("Lệnh / Phím", style="bold green", width=20)
    cmd_table.add_column("Chức năng", style="white")
    cmd_table.add_row("/help, /samples", "Xem bảng lệnh và câu hỏi mẫu theo chủ đề")
    cmd_table.add_row("1 - 8", "Chọn nhanh câu hỏi mẫu tương ứng để hỏi ngay")
    cmd_table.add_row("/stats", "Xem thống kê số chunk, tài liệu và chế độ truy xuất")
    cmd_table.add_row("/history", "Xem lại lịch sử hội thoại trong phiên hiện tại")
    cmd_table.add_row("/clear", "Xóa lịch sử hội thoại trong phiên hiện tại")
    cmd_table.add_row("quit, exit", "Lưu lịch sử (nếu có) và thoát chương trình")
    console.print(cmd_table)

    sample_table = Table(
        title="CÂU HỎI MẪU GỢI Ý THEO CHỦ ĐỀ",
        box=box.ROUNDED,
        show_header=True,
        header_style="bold cyan",
    )
    sample_table.add_column("#", style="bold yellow", justify="right", width=4)
    sample_table.add_column("Chủ đề", style="bold magenta", width=26)
    sample_table.add_column("Câu hỏi mẫu", style="white")

    idx = 1
    for topic, questions in SAMPLE_TOPICS.items():
        for q_idx, q in enumerate(questions):
            topic_label = topic if q_idx == 0 else ""
            sample_table.add_row(str(idx), topic_label, q)
            idx += 1

    console.print(sample_table)


def print_stats(chunks: list, retriever: HybridRetriever, history: list[dict]) -> None:
    sources = sorted({c.source for c in chunks})
    vec_status = "Sẵn sàng (Vector + BM25)" if retriever.embeddings is not None else "Fallback BM25"
    stats_table = Table(
        title="THỐNG KÊ HỆ THỐNG",
        box=box.ROUNDED,
        show_header=True,
        header_style="bold cyan",
    )
    stats_table.add_column("Chỉ số", style="bold green", width=26)
    stats_table.add_column("Giá trị", style="white")
    stats_table.add_row("Tổng số chunks", str(len(chunks)))
    stats_table.add_row("Số file tài liệu (.txt)", str(len(sources)))
    stats_table.add_row("Chế độ truy xuất", vec_status)
    stats_table.add_row("Model embedding", retriever.model_name)
    stats_table.add_row("Lượt hỏi trong phiên", str(len(history)))
    console.print(stats_table)


def save_history(history: list[dict], path: Path = HISTORY_FILE) -> None:
    if not history:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")


def print_history(history: list[dict]) -> None:
    if not history:
        console.print("[yellow]Chưa có lịch sử hội thoại trong phiên này.[/yellow]")
        return

    for i, item in enumerate(history, start=1):
        header = f"Lượt #{i} • {item['time']} — Hỏi: {item['query']}"
        body = Text.from_ansi(item["answer"]) if "\x1b[" in item["answer"] else Text(item["answer"])
        console.print(
            Panel(
                body,
                title=header,
                title_align="left",
                border_style="blue",
                box=box.ROUNDED,
            )
        )


def render_answer_panel(query: str, answer: str) -> None:
    console.print(
        Panel(
            Text(answer),
            title=f"[bold green]Trả lời cho:[/bold green] [white]{query}[/white]",
            title_align="left",
            border_style="green",
            box=box.ROUNDED,
            padding=(0, 1),
        )
    )


def run_chat() -> None:
    chunks = load_chunks(DATA_DIR)
    retriever = HybridRetriever(chunks)
    history: list[dict] = []
    samples = get_flat_samples()

    print_banner()

    while True:
        try:
            raw_input = console.input("\n[bold cyan]Bạn:[/bold cyan] ").strip()
        except (KeyboardInterrupt, EOFError):
            save_history(history)
            console.print("\n[yellow]Đã lưu lịch sử và thoát.[/yellow]")
            break

        if not raw_input:
            continue

        cmd = raw_input.lower()
        if cmd in {"quit", "exit"}:
            save_history(history)
            console.print("[green]Đã lưu lịch sử và thoát.[/green]")
            break
        if cmd in {"/help", "/samples"}:
            print_help_and_samples()
            continue
        if cmd == "/stats":
            print_stats(chunks, retriever, history)
            continue
        if cmd == "/history":
            print_history(history)
            continue
        if cmd == "/clear":
            history.clear()
            console.print("[yellow]Đã xóa lịch sử phiên hiện tại.[/yellow]")
            continue

        if raw_input.isdigit():
            idx = int(raw_input)
            if 1 <= idx <= len(samples):
                query = samples[idx - 1]
                console.print(f"[dim][Chọn mẫu #{idx}] ->[/dim] [italic white]{query}[/italic white]")
            else:
                console.print(
                    f"[red]Số thứ tự chỉ từ 1 đến {len(samples)}. Gõ /samples để xem danh sách.[/red]"
                )
                continue
        else:
            query = raw_input

        expanded = expand_query(query)
        results = retriever.search(expanded, top_k=5)
        response = format_grounded_answer(
            query=query,
            results=results,
            expanded_query=expanded,
            log_unanswered=True,
        )
        answer = str(response.get("answer", ""))

        render_answer_panel(query, answer)

        history.append({
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "query": query,
            "answer": answer,
        })


if __name__ == "__main__":
    run_chat()


