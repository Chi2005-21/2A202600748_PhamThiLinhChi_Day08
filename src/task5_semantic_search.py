"""
Task 5 — Semantic Search Module.
Tìm kiếm ngữ nghĩa (dense retrieval) dựa trên index đã lưu từ Task 4.
"""

import json
import math
import pickle
from pathlib import Path

# ===========================================================================
# 1. ĐỊNH NGHĨA ĐƯỜNG DẪN (Giống Task 4)
# ===========================================================================
BASE_DIR = Path(__file__).parent.parent
INDEX_DIR = BASE_DIR / "data" / "index"
STANDARDIZED_DIR = BASE_DIR / "data" / "standardized"

# ===========================================================================
# 2. BIẾN TOÀN CỤC ĐỂ LƯU TRỮ INDEX SAU KHI LOAD
# ===========================================================================
_CHUNKS = None
_EMBEDDINGS = None
_VOCAB = None


# ===========================================================================
# 3. CÁC HÀM HỖ TRỢ
# ===========================================================================
def tokenize(text: str) -> list:
    """Vietnamese-friendly tokenization: lowercase + word-boundary split."""
    import re
    return re.findall(r'\b[\w]+\b', text.lower())


def _load_index():
    """Đọc index từ file disk (do Task 4 đã lưu) vào bộ nhớ."""
    global _CHUNKS, _EMBEDDINGS, _VOCAB
    
    # Nếu đã load rồi thì không load lại nữa (tiết kiệm thời gian)
    if _CHUNKS is not None:
        return
    
    index_json_path = INDEX_DIR / "index.json"
    embeddings_pkl_path = INDEX_DIR / "embeddings.pkl"
    
    if not index_json_path.exists() or not embeddings_pkl_path.exists():
        raise FileNotFoundError(
            "❌ Không tìm thấy file index! Vui lòng chạy Task 4 (task4_chunking_indexing.py) trước."
        )
    
    # Đọc file JSON
    with open(index_json_path, "r", encoding="utf-8") as f:
        idx = json.load(f)
    
    # Đọc file PKL (chứa embeddings)
    with open(embeddings_pkl_path, "rb") as f:
        emb = pickle.load(f)
    
    # Gán vào biến toàn cục
    _CHUNKS = idx["chunks"]
    _VOCAB = idx["vocab"]
    _EMBEDDINGS = emb["embeddings"]
    
    print(f"✅ Đã load thành công: {len(_CHUNKS)} chunks, vocab size: {len(_VOCAB)}")


# ===========================================================================
# 4. HÀM TÌM KIẾM CHÍNH
# ===========================================================================
def embed_query(query: str) -> list:
    """Embed query bằng cùng logic TF-IDF vocab như ở Task 4."""
    _load_index()
    tokens = tokenize(query)
    vec = [0.0] * len(_VOCAB)
    tf = {}
    for t in tokens:
        tf[t] = tf.get(t, 0) + 1
    
    # Tránh lỗi chia cho 0 nếu query rỗng
    num_tokens = len(tokens) if tokens else 1 
    
    for t, count in tf.items():
        if t in _VOCAB:
            vec[_VOCAB[t]] = count / num_tokens
            
    # L2 Normalization
    norm = math.sqrt(sum(x*x for x in vec)) or 1.0
    return [x/norm for x in vec]


def semantic_search(query: str, top_k: int = 5) -> list[dict]:
    """
    Tìm kiếm ngữ nghĩa sử dụng vector similarity (Cosine Similarity).
    """
    _load_index()
    query_vec = embed_query(query)
    
    # Tính Cosine Similarity (Dot product của 2 vector đã L2-normalized)
    scores = [(sum(q*e for q, e in zip(query_vec, emb)), i)
              for i, emb in enumerate(_EMBEDDINGS)]
    
    # Sắp xếp giảm dần theo điểm số
    scores.sort(reverse=True, key=lambda x: x[0])
    
    # Return top_k results, chỉ lấy những chunk có độ tương đồng > 0
    return [
        {
            "content": _CHUNKS[i]["content"], 
            "score": float(s), 
            "metadata": _CHUNKS[i]["metadata"]
        }
        for s, i in scores[:top_k] if s > 0.0
    ]


# ===========================================================================
# 5. TEST MODULE
# ===========================================================================
if __name__ == "__main__":
    print("="*70)
    print("🔍 TESTING TASK 5: SEMANTIC SEARCH")
    print("="*70)
    
    # Test Case 1: Tìm kiếm liên quan đến tin tức (Nghệ sĩ)
    query1 = "Long Nhật ma túy đá"
    print(f"\n📌 Query 1: '{query1}'")
    results1 = semantic_search(query1, top_k=3)
    for idx, res in enumerate(results1, 1):
        print(f"  [{idx}] Score: {res['score']:.4f} | Source: {res['metadata']['source']}")
        print(f"      Content: {res['content'][:100]}...\n")
        
    # Test Case 2: Tìm kiếm liên quan đến văn bản luật
    query2 = "hình phạt tù giam tàng trữ chất ma túy"
    print(f"📌 Query 2: '{query2}'")
    results2 = semantic_search(query2, top_k=3)
    for idx, res in enumerate(results2, 1):
        print(f"  [{idx}] Score: {res['score']:.4f} | Source: {res['metadata']['source']}")
        print(f"      Content: {res['content'][:100]}...\n")
        
    print("✅ Task 5 completed successfully!")