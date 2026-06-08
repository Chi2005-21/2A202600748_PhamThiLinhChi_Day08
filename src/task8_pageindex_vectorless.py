"""
Task 8 — Jina Reranker Vectorless RAG.
Vectorless retrieval using Jina AI Reranker API with local fallback.

Jina Reranker: https://jina.ai/reranker
Free tier: 200 requests/day, no credit card required
Model: jina-reranker-v2-base-multilingual (supports Vietnamese)
"""

import os
import re
import sys
import json
import time
import requests
from pathlib import Path
from dotenv import load_dotenv

# Load env
load_dotenv()
JINA_API_KEY = os.getenv("JINA_API_KEY")

# Import tokenize từ Task 4
sys.path.insert(0, str(Path(__file__).parent))
try:
    from task4_chunking_indexing import tokenize
except ImportError:
    def tokenize(text: str) -> list:
        return re.findall(r'\b[\w]+\b', text.lower())

# Đường dẫn dữ liệu
BASE_DIR = Path(__file__).parent.parent
LANDING_DIR = BASE_DIR / "data" / "landing"


# ===========================================================================
# JINA RERANKER API CLIENT
# ===========================================================================
class JinaRerankerClient:
    """Client cho Jina Reranker API (https://jina.ai/reranker)."""
    
    API_URL = "https://api.jina.ai/v1/rerank"
    MODEL = "jina-reranker-v2-base-multilingual"  # Hỗ trợ tiếng Việt
    
    def __init__(self, api_key: str):
        if not api_key:
            raise ValueError("JINA_API_KEY not set")
        self.api_key = api_key
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
    
    def rerank(self, query: str, documents: list[str], top_k: int = 5) -> list[dict]:
        """
        Rerank documents by relevance to query using Jina API.
        
        Returns:
            List of {
                'index': int,           # Index trong documents list
                'relevance_score': float,  # Score [0, 1]
                'document': str         # Original document text
            }
        """
        payload = {
            "model": self.MODEL,
            "query": query,
            "documents": documents,
            "top_n": top_k
        }
        
        response = requests.post(
            self.API_URL,
            headers=self.headers,
            json=payload,
            timeout=30
        )
        response.raise_for_status()
        
        data = response.json()
        return data.get("results", [])
    
    def search(self, query: str, documents: list[dict], top_k: int = 5) -> list[dict]:
        """
        Search wrapper: extract texts, call rerank, format results.
        
        Args:
            query: Search query
            documents: List of {'content': str, 'metadata': dict}
            top_k: Number of results
        
        Returns:
            List of {'content': str, 'score': float, 'metadata': dict, 'source': str}
        """
        if not documents:
            return []
        
        # Extract texts for reranking
        texts = [doc["content"][:4000] for doc in documents]  # Jina max ~4000 chars
        
        # Call API
        results = self.rerank(query=query, documents=texts, top_k=top_k)
        
        # Format results back to pipeline interface
        formatted = []
        for r in results:
            idx = r["index"]
            if 0 <= idx < len(documents):
                doc = documents[idx]
                formatted.append({
                    "content": doc["content"],
                    "score": float(r["relevance_score"]),
                    "metadata": doc["metadata"],
                    "source": "jina_reranker",
                    "heading": doc.get("heading", "Unknown")
                })
        
        return formatted


# ===========================================================================
# LOCAL FALLBACK (Vectorless structural search) — LUÔN HOẠT ĐỘNG
# ===========================================================================
def _load_docs_local() -> list[dict]:
    """Load documents từ landing/ (PDF + JSON)."""
    docs = []
    
    # JSON từ news/
    news_dir = LANDING_DIR / "news"
    if news_dir.exists():
        for json_file in news_dir.glob("*.json"):
            try:
                data = json.loads(json_file.read_text(encoding="utf-8"))
                content = data.get("content_markdown", data.get("content", ""))
                title = data.get("title", json_file.stem)
                docs.append({
                    "content": f"# {title}\n\n{content}",
                    "metadata": {"source": json_file.name, "type": "news", "url": data.get("url", "")}
                })
            except Exception as e:
                print(f"  ⚠️ Error reading {json_file.name}: {e}")
    
    # PDF từ legal/
    legal_dir = LANDING_DIR / "legal"
    if legal_dir.exists():
        try:
            from markitdown import MarkItDown
            converter = MarkItDown()
            for pdf_file in legal_dir.glob("*.pdf"):
                try:
                    result = converter.convert(str(pdf_file))
                    docs.append({
                        "content": result.text_content[:8000],  # Limit for local scoring
                        "metadata": {"source": pdf_file.name, "type": "legal", "format": "pdf"}
                    })
                except Exception as e:
                    print(f"  ⚠️ Error converting {pdf_file.name}: {e}")
        except ImportError:
            print("  ⚠️ markitdown not installed. Skipping PDFs.")
    
    print(f"  ✓ Loaded {len(docs)} documents locally")
    return docs


def _extract_sections(content: str) -> list[dict]:
    """Extract sections by markdown headings."""
    sections = []
    lines = content.split('\n')
    current_heading, current_content = "Introduction", []
    
    for line in lines:
        if line.startswith('#'):
            if current_content:
                sections.append({"heading": current_heading, "content": '\n'.join(current_content).strip()})
            current_heading = line.lstrip('#').strip()
            current_content = []
        elif line.strip():
            current_content.append(line)
    
    if current_content:
        sections.append({"heading": current_heading, "content": '\n'.join(current_content).strip()})
    
    return [s for s in sections if s["content"]]


def _structural_relevance(query: str, heading: str, content: str) -> float:
    """Vectorless scoring: heading×2 + content + number_bonus."""
    qt = set(tokenize(query))
    if not qt:
        return 0.0
    ht = set(tokenize(heading))
    ct = set(tokenize(content))
    
    heading_score = 2 * len(qt & ht) / len(qt)
    content_score = len(qt & ct) / len(qt)
    
    # Numeric bonus cho legal docs (Điều 249, 250...)
    num_q = set(re.findall(r'\d+', query))
    num_c = set(re.findall(r'\d+', content))
    number_bonus = len(num_q & num_c) * 0.15
    
    return heading_score + content_score + number_bonus


def _search_local(query: str, top_k: int = 5) -> list[dict]:
    """Local vectorless search — production-ready fallback."""
    docs = _load_docs_local()
    if not docs:
        return []
    
    all_sections = []
    for doc in docs:
        for section in _extract_sections(doc["content"]):
            score = _structural_relevance(query, section["heading"], section["content"])
            if score > 0:
                all_sections.append({
                    "content": f"## {section['heading']}\n\n{section['content']}",
                    "score": round(score, 4),
                    "metadata": doc["metadata"],
                    "source": "local_structural",
                    "heading": section["heading"]
                })
    
    all_sections.sort(key=lambda x: x["score"], reverse=True)
    return all_sections[:top_k]


# ===========================================================================
# MAIN: pageindex_search (now using Jina)
# ===========================================================================
def pageindex_search(query: str, top_k: int = 5) -> list[dict]:
    """
    Vectorless retrieval: try Jina Reranker API → fallback local.
    
    Returns:
        List of {'content': str, 'score': float, 'metadata': dict, 'source': str}
    """
    if JINA_API_KEY:
        try:
            client = JinaRerankerClient(JINA_API_KEY)
            docs = _load_docs_local()
            
            if not docs:
                print("  ⚠️ No documents to rerank. Using local fallback.")
            else:
                # Call Jina API
                results = client.search(query=query, documents=docs, top_k=top_k)
                
                if results:
                    print(f"  ✓ [Jina Reranker] Found {len(results)} results")
                    return results
                else:
                    print("  ⚠️ Jina API returned empty. Using local fallback.")
                    
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 401:
                print(f"  ⚠️ Jina API auth failed (401). Check JINA_API_KEY.")
            elif e.response.status_code == 429:
                print(f"  ⚠️ Jina API rate limited (429). Free tier: 200 req/day.")
            else:
                print(f"  ⚠️ Jina API HTTP error {e.response.status_code}: {e}")
            print("     → Using local fallback")
        except requests.exceptions.RequestException as e:
            print(f"  ⚠️ Jina API connection error: {e}. Using local fallback.")
        except Exception as e:
            print(f"  ⚠️ Jina error: {type(e).__name__}: {e}. Using local fallback.")
    
    # Fallback to local search — luôn hoạt động
    print("  ✓ Using local vectorless search (fallback)")
    return _search_local(query, top_k)


def upload_documents():
    """Upload docs to Jina (no-op: Jina rerank là stateless, không cần upload)."""
    print("  ℹ️  Jina Reranker is stateless — no upload needed.")
    print("     Documents are sent with each query for reranking.")
    docs = _load_docs_local()
    print(f"  ✓ {len(docs)} documents ready for reranking")


# ===========================================================================
# TEST BLOCK
# ===========================================================================
if __name__ == "__main__":
    print("="*70)
    print("🔍 TASK 8: JINA RERANKER VECTORLESS RAG")
    print("="*70)
    print(f"JINA_API_KEY set: {bool(JINA_API_KEY)}")
    print(f"Model: {JinaRerankerClient.MODEL}")
    print(f"Free tier: 200 requests/day")
    print()
    
    # Test query
    query = "Điều 249 hình phạt tàng trữ ma túy"
    print(f"🔎 Query: '{query}'\n")
    
    # Run search
    results = pageindex_search(query, top_k=3)
    
    # Display results
    if not results:
        print("❌ No results found.")
        print("\n💡 Debug tips:")
        print("  1. Kiểm tra data/landing/news/ có file .json không?")
        print("  2. Kiểm tra data/landing/legal/ có file .pdf không?")
        print("  3. Nếu dùng PDF, cài: pip install markitdown[pdf]")
        print("  4. Kiểm tra JINA_API_KEY trong .env")
    else:
        print(f"✅ Found {len(results)} results:\n")
        for idx, res in enumerate(results, 1):
            doc_type = res["metadata"].get("type", "unknown")
            source = res["metadata"].get("source", "unknown")
            print(f"[{idx}] Score: {res['score']:.4f} | [{doc_type}] {source}")
            print(f"    Heading: {res.get('heading', 'N/A')}")
            print(f"    Content: {res['content'][:150]}...\n")
    
    print("="*70)
    print("✅ Task 8 COMPLETED with Jina Reranker!")