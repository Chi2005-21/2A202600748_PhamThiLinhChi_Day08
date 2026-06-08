# ===========================================================================
# TASK 4: Chunking & Indexing
# ===========================================================================
 
# CONFIG — Giải thích lựa chọn
# CHUNK_SIZE=500: Một điều luật thường 200-600 ký tự; 500 giữ đủ ngữ cảnh
# CHUNK_OVERLAP=50: 10% overlap tránh mất thông tin ở ranh giới
# EMBEDDING: TF-IDF — free, no API, deterministic, tốt cho từ khóa pháp lý
# VECTOR_STORE: In-memory + pickle — portable, không cần Docker/server
import json
import re
import math
import pickle
from pathlib import Path

# ===========================================================================
# CONFIG & PATHS
# ===========================================================================
# Định nghĩa đường dẫn (giống Task 3)
BASE_DIR = Path(__file__).parent.parent
STANDARDIZED_DIR = BASE_DIR / "data" / "standardized"
INDEX_DIR = BASE_DIR / "data" / "index"

# Đảm bảo thư mục index tồn tại
INDEX_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


def tokenize(text: str) -> list:
    """Vietnamese-friendly tokenization: lowercase + word-boundary split."""
    # \w trong Python 3 đã hỗ trợ Unicode, nên sẽ bắt được cả chữ có dấu tiếng Việt
    return re.findall(r'\b[\w]+\b', text.lower())


def load_documents() -> list:
    """Task 4.1: Load all markdown files from standardized directory."""
    documents = []
    for md_file in STANDARDIZED_DIR.rglob("*.md"):
        content = md_file.read_text(encoding="utf-8")
        
        # ✅ Strip YAML frontmatter CẨN THẬN
        original_content = content
        if content.strip().startswith("---"):
            parts = content.split("---", 2)
            if len(parts) >= 3 and parts[2].strip():
                content = parts[2].strip()
            # Nếu không có content sau YAML, giữ nguyên
            elif len(parts) >= 2 and parts[1].strip():
                content = parts[1].strip()
        
        # ✅ Skip file thực sự rỗng, nhưng không skip file ngắn
        if not content.strip():
            print(f"  ⚠️ Skipping empty file: {md_file.name}")
            continue
            
        doc_type = "legal" if "legal" in str(md_file).lower() else "news"
        documents.append({
            "content": content,
            "metadata": {"source": md_file.name, "type": doc_type}
        })
        print(f"  ✓ Loaded {md_file.name}: {len(content)} chars")
    return documents


def chunk_documents(documents: list) -> list:
    """Task 4.2: RecursiveCharacterTextSplitter (Custom implementation)."""
    separators = ["\n\n", "\n", ". ", " ", ""]
    
    def split_recursive(text, sep_idx=0):
        if len(text) <= CHUNK_SIZE:
            return [text]
        
        sep = separators[sep_idx] if sep_idx < len(separators) else ""
        
        if sep and sep in text:
            parts = text.split(sep)
            results = []
            current = ""
            
            for part in parts:
                candidate = current + (sep if current else "") + part
                if len(candidate) <= CHUNK_SIZE:
                    current = candidate
                else:
                    if current:
                        results.append(current)
                    
                    # Nếu phần còn lại vẫn lớn hơn CHUNK_SIZE, đệ quy xuống separator nhỏ hơn
                    if len(part) > CHUNK_SIZE and sep_idx + 1 < len(separators):
                        results.extend(split_recursive(part, sep_idx + 1))
                    else:
                        current = part
            
            if current:
                results.append(current)
            return results
        else:
            # Fallback: cắt cứng theo CHUNK_SIZE nếu không tìm thấy separator
            return [text[i:i + CHUNK_SIZE] for i in range(0, len(text), CHUNK_SIZE - CHUNK_OVERLAP)]
    
    chunks = []
    for doc in documents:
        splits = split_recursive(doc["content"])
        for i, chunk_text in enumerate(splits):
            # ✅ Chỉ filter chunk thực sự rỗng, chấp nhận chunk ngắn
            if chunk_text.strip():  # Không filter theo độ dài
                chunks.append({
                    "content": chunk_text.strip(), 
                    "metadata": {**doc["metadata"], "chunk_index": i}
                })
    
    # ✅ Debug log
    print(f"  📊 Chunked {len(documents)} docs → {len(chunks)} chunks")
    return chunks

def build_tfidf_index(chunks: list) -> tuple:
    """Task 4.3: Build TF-IDF embeddings (Custom implementation)."""
    texts = [c["content"] for c in chunks]
    tokenized = [tokenize(t) for t in texts]
    
    N = len(texts)
    df_count = {}
    for tokens in tokenized:
        for t in set(tokens):
            df_count[t] = df_count.get(t, 0) + 1
    
    # Smoothed IDF
    idf = {t: math.log(N / (1 + df)) for t, df in df_count.items()}
    
    # Select top-512 terms by IDF
    top_terms = sorted(idf.items(), key=lambda x: -x[1])[:512]
    vocab = {w: i for i, (w, _) in enumerate(top_terms)}
    dim = len(vocab)
    
    embeddings = []
    for tokens in tokenized:
        vec = [0.0] * dim
        tf = {}
        for t in tokens:
            tf[t] = tf.get(t, 0) + 1
            
        # Sửa lỗi chia cho 0: dùng max(len(tokens), 1)
        num_tokens = max(len(tokens), 1)
        
        for t, count in tf.items():
            if t in vocab:
                vec[vocab[t]] = (count / num_tokens) * idf.get(t, 0)
                
        # L2 Normalization
        norm = math.sqrt(sum(x*x for x in vec)) or 1.0
        embeddings.append([x/norm for x in vec])
    
    return embeddings, vocab


def task4_chunking_indexing():
    """Run full Task 4 pipeline: load → chunk → embed → save index."""
    print("Task 4: Chunking & Indexing")
    print(f"  Config: chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}")
    print(f"  Embedding: TF-IDF (512 dim), Vector Store: in-memory+pickle")
    
    docs = load_documents()
    print(f"  ✓ Loaded {len(docs)} documents")
    
    chunks = chunk_documents(docs)
    print(f"  ✓ Created {len(chunks)} chunks")
    
    embeddings, vocab = build_tfidf_index(chunks)
    print(f"  ✓ Built TF-IDF index (dim={len(embeddings[0]) if embeddings else 0})")
    
    # Save index
    index_json_path = INDEX_DIR / "index.json"
    embeddings_pkl_path = INDEX_DIR / "embeddings.pkl"
    
    with open(index_json_path, "w", encoding="utf-8") as f:
        json.dump({"chunks": chunks, "vocab": vocab, "embedding_dim": len(embeddings[0]) if embeddings else 0}, f, ensure_ascii=False, indent=2)
        
    with open(embeddings_pkl_path, "wb") as f:
        pickle.dump({"embeddings": embeddings, "vocab": vocab}, f)
    
    print(f"  ✓ Saved index to {INDEX_DIR}")
    return chunks, embeddings, vocab


# ===========================================================================
# GLOBAL INDEX (loaded once)
# ===========================================================================
_CHUNKS = None
_EMBEDDINGS = None
_VOCAB = None
_BM25 = None
_DOCS = None


def _load_index():
    """Load index from disk into global variables."""
    global _CHUNKS, _EMBEDDINGS, _VOCAB, _BM25, _DOCS
    
    if _CHUNKS is not None:
        return
    
    if not (INDEX_DIR / "index.json").exists():
        print("⚠ Index not found. Please run task4_chunking_indexing() first.")
        return
    
    with open(INDEX_DIR / "index.json", "r", encoding="utf-8") as f:
        idx = json.load(f)
    with open(INDEX_DIR / "embeddings.pkl", "rb") as f:
        emb = pickle.load(f)
    
    _CHUNKS = idx["chunks"]
    _VOCAB = idx["vocab"]
    _EMBEDDINGS = emb["embeddings"]
    
    # Build BM25
    try:
        from rank_bm25 import BM25Okapi
        _BM25 = BM25Okapi([tokenize(c["content"]) for c in _CHUNKS])
    except ImportError:
        print("⚠ rank-bm25 not installed. Run: pip install rank-bm25")
        _BM25 = None
    
    # Load docs for pageindex/metadata lookup
    _DOCS = {}
    for md_file in STANDARDIZED_DIR.rglob("*.md"):
        content = md_file.read_text(encoding="utf-8")
        _DOCS[md_file.name] = {
            "content": content,
            "metadata": {"source": md_file.name, "type": "legal" if "legal" in str(md_file).lower() else "news"}
        }


# ===========================================================================
# ENTRY POINT
# ===========================================================================
if __name__ == "__main__":
    task4_chunking_indexing()