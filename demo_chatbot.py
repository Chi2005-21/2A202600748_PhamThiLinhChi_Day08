"""
demo_chatbot.py

Simple command-line chatbot demo for the Day 08 RAG retrieval pipeline.

This script:
- builds the index if missing
- runs the retrieval pipeline from src/task9_retrieval_pipeline.py
- prints top results with citations
- composes a simple answer from retrieved chunks

Usage:
    python demo_chatbot.py

Type 'exit' or 'quit' to end the session.
"""

import sys
from pathlib import Path
from typing import List

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

from src.task4_chunking_indexing import task4_chunking_indexing
from src.task9_retrieval_pipeline import retrieve

INDEX_JSON = ROOT_DIR / "data" / "index" / "index.json"
EMBEDDINGS_PKL = ROOT_DIR / "data" / "index" / "embeddings.pkl"


def ensure_index() -> None:
    """Build the TF-IDF index if it does not exist."""
    if INDEX_JSON.exists() and EMBEDDINGS_PKL.exists():
        print("✅ Index đã tồn tại. Bỏ qua bước build.")
        return

    print("⚙️  Chưa tìm thấy index. Đang build index từ data/standardized...")
    task4_chunking_indexing()
    print("✅ Build index xong.")


def format_result(result: dict, rank: int) -> str:
    source = result["metadata"].get("source", "unknown")
    chunk_idx = result["metadata"].get("chunk_index", None)
    source_label = f"{source}" + (f" (chunk {chunk_idx})" if chunk_idx is not None else "")
    snippet = result["content"].replace("\n", " ").strip()
    if len(snippet) > 280:
        snippet = snippet[:280].rstrip() + "..."

    return f"{rank}. [{source_label}] score={result['score']:.4f}\n   {snippet}"


def compose_answer(query: str, results: List[dict]) -> str:
    if not results:
        return "Xin lỗi, tôi không tìm thấy thông tin phù hợp. Hãy thử câu hỏi khác."

    lines = ["Tôi đã tìm được các đoạn trích sau cho câu hỏi của bạn:"]
    for idx, item in enumerate(results, 1):
        source = item["metadata"].get("source", "unknown")
        chunk_idx = item["metadata"].get("chunk_index", "?" )
        content = item["content"].replace("\n", " ").strip()
        if len(content) > 360:
            content = content[:360].rstrip() + "..."
        lines.append(f"[{idx}] {content}")
        lines.append(f"    → Nguồn: {source}, chunk={chunk_idx}, điểm={item['score']:.4f}")

    lines.append("\nGợi ý trả lời: dựa trên các đoạn trích trên, bạn có thể tham khảo nội dung và trích dẫn nguồn tương ứng.")
    return "\n".join(lines)


def run_chatbot() -> None:
    print("""
=========================================
Simple Retrieval Chatbot Demo
=========================================
Nhập câu hỏi liên quan tới luật và báo chí về ma túy.
Type 'exit' hoặc 'quit' để thoát.
""")

    ensure_index()

    while True:
        query = input("Bạn: ").strip()
        if not query:
            continue
        if query.lower() in {"exit", "quit", "q"}:
            print("Kết thúc phiên chatbot. Chào bạn!")
            break

        print("\nĐang truy xuất thông tin... vui lòng đợi vài giây.\n")
        results = retrieve(query, top_k=3)

        if not results:
            print("Không tìm thấy kết quả phù hợp. Hãy thử câu hỏi khác.\n")
            continue

        print(compose_answer(query, results))
        print("\n---\n")


if __name__ == "__main__":
    run_chatbot()
