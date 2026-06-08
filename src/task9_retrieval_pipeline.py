"""
Task 9 — Retrieval Pipeline Hoàn Chỉnh.

Kết hợp semantic search + lexical search + reranking + PageIndex fallback
thành một pipeline thống nhất.

Logic:
    1. Chạy semantic_search + lexical_search song song
    2. Merge kết quả (RRF hoặc weighted fusion)
    3. Rerank
    4. Nếu top result score < threshold → fallback sang PageIndex
    5. Return top_k results
"""

import sys
from pathlib import Path

# ✅ Fix import: thêm src vào path để import các task khác
sys.path.insert(0, str(Path(__file__).parent))

# Import các hàm từ các task trước
from task5_semantic_search import semantic_search
from task6_lexical_search import lexical_search
from task7_reranking import rerank_rrf, rerank_cross_encoder  # ✅ Thêm rerank_cross_encoder
from task8_pageindex_vectorless import pageindex_search


# =============================================================================
# CONFIGURATION
# =============================================================================
SCORE_THRESHOLD = 0.3   # Nếu best score < threshold → fallback PageIndex
DEFAULT_TOP_K = 5
RERANK_METHOD = "cross_encoder"  # "cross_encoder" | "mmr" | "rrf"


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================
def _normalize_scores(results: list[dict]) -> list[dict]:
    """Normalize scores to [0,1] cho fair RRF fusion."""
    if not results:
        return results
    scores = [r["score"] for r in results]
    mx = max(scores) if scores else 1.0
    mn = min(scores) if scores else 0.0
    
    # Avoid division by zero if all scores are same
    if mx == mn:
        return [{**r, "score": 1.0} for r in results]
    
    return [{**r, "score": (r["score"] - mn) / (mx - mn)} for r in results]


# =============================================================================
# MAIN FUNCTION: retrieve
# =============================================================================
def retrieve(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    score_threshold: float = SCORE_THRESHOLD,
    use_reranking: bool = True,
) -> list[dict]:
    """
    Retrieval pipeline hoàn chỉnh với fallback logic.

    Pipeline:
        Query
          ├→ Semantic Search → results_dense
          ├→ Lexical Search  → results_sparse
          │
          ├→ Merge (RRF) → merged_results
          ├→ Rerank → reranked_results
          │
          └→ If best_score < threshold:
                └→ PageIndex Vectorless → fallback_results

    Args:
        query: Câu truy vấn
        top_k: Số lượng kết quả cuối cùng
        score_threshold: Ngưỡng điểm tối thiểu cho hybrid results
        use_reranking: Có áp dụng reranking hay không

    Returns:
        List of {
            'content': str,
            'score': float,
            'metadata': dict,
            'source': str  # 'hybrid' hoặc 'pageindex'
        }
    """
    print(f"🔍 Retrieving: '{query}'")
    
    # Step 1: Chạy semantic + lexical search (lấy nhiều hơn để merge tốt hơn)
    print("  ├─→ Running semantic search...")
    dense_results = semantic_search(query, top_k=top_k * 2)
    print(f"  │   ✓ Found {len(dense_results)} dense results")
    
    print("  ├─→ Running lexical search...")
    sparse_results = lexical_search(query, top_k=top_k * 2)
    print(f"  │   ✓ Found {len(sparse_results)} sparse results")
    
    # Step 2: Normalize scores để RRF hoạt động công bằng
    dense_normalized = _normalize_scores(dense_results)
    sparse_normalized = _normalize_scores(sparse_results)
    
    # Step 3: Merge bằng RRF
    print("  ├─→ Merging results (RRF)...")
    merged = rerank_rrf([dense_normalized, sparse_normalized], top_k=top_k * 2)
    
    # Mark source cho tracking
    for item in merged:
        item["source"] = "hybrid"
    print(f"  │   ✓ Merged {len(merged)} unique results")
    
    # Step 4: Rerank nếu được bật
    if use_reranking and merged:
        print(f"  ├─→ Reranking ({RERANK_METHOD})...")
        final_results = rerank_cross_encoder(query, merged, top_k=top_k)
    else:
        final_results = merged[:top_k]
    
    # Step 5: Check threshold → fallback PageIndex nếu kết quả kém
    best_score = final_results[0]["score"] if final_results else 0.0
    
    if not final_results or best_score < score_threshold:
        print(f"  ├─⚠️ Hybrid best_score={best_score:.3f} < {score_threshold}")
        print(f"  │   → Fallback to PageIndex vectorless search...")
        fallback_results = pageindex_search(query, top_k=top_k)
        
        if fallback_results:
            print(f"  └─✓ PageIndex returned {len(fallback_results)} results")
            return fallback_results
        else:
            print(f"  └─⚠️ PageIndex also returned no results")
            return []
    
    print(f"  └─✓ Hybrid best_score={best_score:.3f} >= {score_threshold}")
    return final_results[:top_k]


# =============================================================================
# TEST BLOCK
# =============================================================================
if __name__ == "__main__":
    print("="*70)
    print("🚀 TESTING TASK 9: RETRIEVAL PIPELINE")
    print("="*70)
    
    test_queries = [
        "Hình phạt cho tội tàng trữ trái phép chất ma tuý",
        "Nghệ sĩ nào bị bắt vì sử dụng ma tuý năm 2024",
        "Luật phòng chống ma tuý 2021 quy định gì về cai nghiện",
    ]
    
    for idx, q in enumerate(test_queries, 1):
        print(f"\n[{idx}/{len(test_queries)}] Query: '{q}'")
        print("-"*60)
        
        results = retrieve(q, top_k=3)
        
        if not results:
            print("  ❌ No results found")
        else:
            print(f"\n  ✅ Found {len(results)} results:\n")
            for i, r in enumerate(results, 1):
                source_type = r.get("metadata", {}).get("type", "unknown")
                print(f"  {i}. [{r['score']:.3f}] [{source_type}] {r['metadata'].get('source')}")
                print(f"     {r['content'][:100]}...")
    
    print("\n" + "="*70)
    print("✅ Task 9 testing completed!")