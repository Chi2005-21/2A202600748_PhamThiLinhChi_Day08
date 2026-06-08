"""
Task 6 — Lexical Search (BM25).
Tìm kiếm từ khóa chính xác dựa trên thuật toán Okapi BM25.
"""

import sys
from pathlib import Path

# ✅ BẮT BUỘC: Thêm thư mục src vào path
sys.path.insert(0, str(Path(__file__).parent))

# Import MODULE thay vì import biến riêng lẻ (giúp đồng bộ biến global)
import task4_chunking_indexing as t4

# Import Task 5 để so sánh (có try/except để tránh crash nếu chưa có)
try:
    from task5_semantic_search import semantic_search
except ImportError:
    semantic_search = None


def lexical_search(query: str, top_k: int = 10) -> list[dict]:
    """
    Task 6: BM25 lexical search.
    
    Returns:
        List of {'content': str, 'score': float, 'metadata': dict}
        Sorted by score descending.
    """
    # 1. Load index (sẽ tự động khởi tạo t4._BM25 trong module Task 4)
    t4._load_index()

    # 2. Nếu vẫn None, tự khởi tạo BM25 trực tiếp tại đây (fallback an toàn)
    if t4._BM25 is None:
        try:
            from rank_bm25 import BM25Okapi
            t4._BM25 = BM25Okapi([t4.tokenize(c["content"]) for c in t4._CHUNKS])
        except ImportError:
            print("⚠️ rank-bm25 chưa được cài đặt. Vui lòng chạy: pip install rank-bm25")
            return []

    # 3. Tokenize query và tính điểm BM25
    query_tokens = t4.tokenize(query)
    scores = t4._BM25.get_scores(query_tokens)
    
    # 4. Lấy top_k chỉ số có điểm cao nhất
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    
    # 5. Format kết quả, chỉ lấy chunk có score > 0
    return [
        {
            "content": t4._CHUNKS[idx]["content"], 
            "score": float(scores[idx]), 
            "metadata": t4._CHUNKS[idx]["metadata"]
        }
        for idx in top_indices if scores[idx] > 0.0
    ]


# ===========================================================================
# TEST TASK 6
# ===========================================================================
if __name__ == "__main__":
    print("="*70)
    print("🔍 TESTING TASK 6: LEXICAL SEARCH (BM25)")
    print("="*70)
    
    query = "hình phạt tù giam tàng trữ chất ma túy"
    print(f"\n📌 Query: '{query}'\n")
    
    # Chạy BM25
    print("📊 Kết quả BM25 (Lexical):")
    bm25_results = lexical_search(query, top_k=3)
    if not bm25_results:
        print("  ⚠️ Không có kết quả.")
    else:
        for idx, res in enumerate(bm25_results, 1):
            print(f"  [{idx}] Score: {res['score']:.4f} | Source: {res['metadata']['source']}")
            print(f"      Content: {res['content'][:120]}...\n")
            
    # So sánh với Semantic Search (nếu có)
    if semantic_search:
        print("📊 Kết quả Semantic Search (TF-IDF) để so sánh:")
        semantic_results = semantic_search(query, top_k=3)
        if not semantic_results:
            print("  ⚠️ Không có kết quả.")
        else:
            for idx, res in enumerate(semantic_results, 1):
                print(f"  [{idx}] Score: {res['score']:.4f} | Source: {res['metadata']['source']}")
                print(f"      Content: {res['content'][:120]}...\n")
        
    print("✅ Task 6 completed successfully!")