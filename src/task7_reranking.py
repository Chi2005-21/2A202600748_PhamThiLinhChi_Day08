"""
Task 7 — Reranking Module.
Cải thiện chất lượng kết quả tìm kiếm bằng các kỹ thuật reranking.
"""

import math
import sys
from pathlib import Path

# ✅ Import các hàm/biến cần thiết từ Task 4 & 5
sys.path.insert(0, str(Path(__file__).parent))
from task4_chunking_indexing import tokenize, _load_index, _CHUNKS
try:
    from task5_semantic_search import embed_query
except ImportError:
    embed_query = None


def rerank_cross_encoder(query: str, candidates: list, top_k: int = 5) -> list[dict]:
    """
    Cross-encoder reranking via keyword relevance scoring (mock implementation).
    
    Production alternatives:
    - jinaai/jina-reranker-v2-base-multilingual (API free tier)
    - BAAI/bge-reranker-base (local HuggingFace)
    """
    qt = set(tokenize(query))
    
    # Legal keywords có thể mở rộng hoặc load từ config
    legal_kw = {
        'hinh', 'phat', 'tu', 'dieu', 'toi', 'tang', 'tru', 
        'ma', 'tuy', 'nghe', 'si', 'bat', 'heroin', 'nam',
        'nghien', 'su', 'dung', 'mua', 'ban', 'to', 'chuc'
    }
    
    scored = []
    for cand in candidates:
        ct = set(tokenize(cand["content"]))
        overlap = len(qt & ct)
        legal_overlap = len(qt & ct & legal_kw)
        
        # Weight legal keywords cao hơn 2x
        score = (overlap + 2 * legal_overlap) / (len(qt) + 1)
        
        item = cand.copy()
        item["score"] = min(score, 1.0)
        item["rerank_method"] = "cross_encoder"
        scored.append(item)
    
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


def rerank_mmr(query: str, candidates: list, top_k: int = 5, lambda_param: float = 0.7) -> list[dict]:
    """
    Maximal Marginal Relevance (MMR) cho diversity.
    
    MMR formula: argmax_d [ λ * sim(q,d) - (1-λ) * max_{d'∈S} sim(d,d') ]
    """
    if not candidates:
        return []
    
    # Tính embedding cho query (dùng hàm từ Task 5 nếu có)
    if embed_query:
        query_vec = embed_query(query)
    else:
        # Fallback: tokenize đơn giản
        query_vec = [1.0 if w in set(tokenize(query)) else 0.0 for w in range(100)]
    
    def cosine_sim(vec1, vec2):
        min_len = min(len(vec1), len(vec2))
        dot = sum(a*b for a, b in zip(vec1[:min_len], vec2[:min_len]))
        n1 = math.sqrt(sum(x*x for x in vec1[:min_len])) or 1.0
        n2 = math.sqrt(sum(x*x for x in vec2[:min_len])) or 1.0
        return dot / (n1 * n2)
    
    # Pre-compute embeddings cho candidates
    cand_embs = []
    for cand in candidates:
        tokens = set(tokenize(cand["content"]))
        emb = [1.0 if i < len(tokens) and list(tokens)[i % len(tokens)] else 0.0 
               for i in range(100)]
        cand_embs.append(emb)
    
    selected = []
    remaining = list(range(len(candidates)))
    
    for _ in range(min(top_k, len(candidates))):
        best_idx, best_score = None, float('-inf')
        
        for idx in remaining:
            relevance = cosine_sim(query_vec, cand_embs[idx])
            
            if selected:
                diversity_scores = [
                    cosine_sim(cand_embs[idx], cand_embs[s]) for s in selected
                ]
                max_sim = max(diversity_scores)
            else:
                max_sim = 0.0
            
            mmr_score = lambda_param * relevance - (1 - lambda_param) * max_sim
            
            if mmr_score > best_score:
                best_score, best_idx = mmr_score, idx
        
        if best_idx is not None:
            selected.append(best_idx)
            remaining.remove(best_idx)
    
    return [
        {**candidates[i], "score": 1.0 - (rank * 0.1), "rerank_method": "mmr"}
        for rank, i in enumerate(selected)
    ]


def rerank_rrf(ranked_lists: list[list[dict]], top_k: int = 5, k: int = 60) -> list[dict]:
    """
    Reciprocal Rank Fusion (RRF) để merge nhiều ranked lists.
    
    RRF(d) = Σ_r 1/(k + rank_r(d))
    """
    rrf_scores = {}
    content_map = {}
    
    for ranked_list in ranked_lists:
        for rank, item in enumerate(ranked_list, 1):
            # ✅ Dùng unique key từ metadata thay vì content[:100]
            key = f"{item['metadata'].get('source', 'unknown')}_{item['metadata'].get('chunk_index', 0)}"
            rrf_scores[key] = rrf_scores.get(key, 0) + 1 / (k + rank)
            content_map[key] = item
    
    sorted_items = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    
    results = []
    for key, score in sorted_items[:top_k]:
        item = content_map[key].copy()
        item["score"] = round(score, 4)
        item["rerank_method"] = "rrf"
        results.append(item)
    
    return results


def rerank(query: str, candidates: list, top_k: int = 5,
           method: str = "cross_encoder", **kwargs) -> list[dict]:
    """Unified reranking interface."""
    if method == "cross_encoder":
        return rerank_cross_encoder(query, candidates, top_k)
    elif method == "mmr":
        return rerank_mmr(query, candidates, top_k, kwargs.get("lambda_param", 0.7))
    elif method == "rrf":
        # kwargs["ranked_lists"] phải là list của các list kết quả
        return rerank_rrf(kwargs.get("ranked_lists", [candidates]), top_k)
    else:
        raise ValueError(f"Unknown rerank method: {method}")


# ===========================================================================
# TEST TASK 7
# ===========================================================================
if __name__ == "__main__":
    print("="*70)
    print("🔍 TESTING TASK 7: RERANKING")
    print("="*70)
    
    # Load index trước
    _load_index()
    
    query = "hình phạt tù giam tàng trữ chất ma túy"
    print(f"\n📌 Query: '{query}'")
    
    # Lấy candidates từ semantic search (Task 5)
    from task5_semantic_search import semantic_search
    candidates = semantic_search(query, top_k=10)
    print(f"  ✓ Found {len(candidates)} candidates from semantic search\n")
    
    # Test Cross-Encoder (mock)
    print("📊 Rerank với Cross-Encoder (mock):")
    ce_results = rerank(query, candidates, top_k=3, method="cross_encoder")
    for idx, res in enumerate(ce_results, 1):
        print(f"  [{idx}] Score: {res['score']:.4f} | Source: {res['metadata']['source']}")
        print(f"      Content: {res['content'][:100]}...\n")
    
    # Test RRF (cần 2 ranked lists)
    print("📊 Rerank với RRF (merge BM25 + Semantic):")
    try:
        from task6_lexical_search import lexical_search
        bm25_results = lexical_search(query, top_k=10)
        rrf_results = rerank(query, [], top_k=3, method="rrf", ranked_lists=[candidates, bm25_results])
        for idx, res in enumerate(rrf_results, 1):
            print(f"  [{idx}] RRF Score: {res['score']:.4f} | Source: {res['metadata']['source']}")
            print(f"      Content: {res['content'][:100]}...\n")
    except ImportError:
        print("  ⚠️ BM25 search not available for RRF test\n")
    
    print("✅ Task 7 completed successfully!")