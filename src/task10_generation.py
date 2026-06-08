"""
Task 10 — Generation with Citation (Gemini Free Tier).
End-to-end RAG: retrieve → reorder → prompt → LLM → citation answer.
"""

import os
import re
import sys
from pathlib import Path
from dotenv import load_dotenv

# Load env
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# ✅ Import các hàm từ Task 9 và Task 4
sys.path.insert(0, str(Path(__file__).parent))
try:
    from task9_retrieval_pipeline import retrieve
    from task4_chunking_indexing import tokenize
except ImportError as e:
    print(f"⚠️ Import error: {e}")
    def tokenize(text: str) -> list:
        return re.findall(r'\b[\w]+\b', text.lower())
    def retrieve(query: str, top_k: int = 5) -> list:
        return []


# ===========================================================================
# CONFIGURATION
# ===========================================================================
SYSTEM_PROMPT = """Bạn là trợ lý nghiên cứu pháp lý chuyên về luật ma túy Việt Nam.

Trả lời câu hỏi bằng tiếng Việt, dựa CHỈ trên context được cung cấp.

QUY TẮC TRÍCH DẪN:
1. Mỗi thông tin thực tế PHẢI có citation dạng [Tên_Nguồn, Năm]
2. Tên nguồn: Dùng tên file không extension (ví dụ: "luat_phong_chong_ma_tuy_2021")
3. Năm: Extract từ filename hoặc dùng "N/A" nếu không rõ
4. Nếu thông tin KHÔNG có trong context → trả lời: "Tôi không thể xác minh thông tin này từ nguồn hiện có."

VÍ DỤ:
"Theo Điều 249, tàng trữ trái phép chất ma túy bị phạt tù từ 1-5 năm [luat_phong_chong_ma_tuy_2021, 2021]."

FORMAT CONTEXT:
Mỗi chunk có dạng:
[DOC_ID] [Nguồn: filename | Loại: legal/news | Score: 0.XX | Năm: YYYY]
Nội dung chunk...

CÂU HỎI:"""

# Hyperparameters
TOP_K_GENERATION = 5
TEMPERATURE = 0.2
TOP_P = 0.9
MAX_TOKENS = 1024


# ===========================================================================
# DOCUMENT REORDERING (Avoid "Lost in the Middle")
# ===========================================================================
def reorder_for_llm(chunks: list[dict]) -> list[dict]:
    """Reorder chunks theo pattern từ Liu et al. (2023)."""
    if len(chunks) <= 3:
        return chunks
    
    sorted_chunks = sorted(chunks, key=lambda x: x.get("score", 0), reverse=True)
    
    reordered = []
    left, right = 0, len(sorted_chunks) - 1
    toggle = True
    
    while left <= right:
        if toggle:
            reordered.append(sorted_chunks[left])
            left += 1
        else:
            reordered.append(sorted_chunks[right])
            right -= 1
        toggle = not toggle
    
    return reordered


# ===========================================================================
# CITATION HELPERS
# ===========================================================================
def _extract_year_from_source(source: str) -> str:
    """Extract year from filename."""
    match = re.search(r'(\d{4})', source)
    return match.group(1) if match else "N/A"


def _get_citation_label(source: str, doc_type: str) -> tuple[str, str]:
    """Map source filename to readable citation."""
    source_clean = source.lower().replace(".md", "").replace(".json", "")
    year = _extract_year_from_source(source)
    
    if doc_type == "legal":
        if any(kw in source_clean for kw in ["phong-chong", "ma-tuy", "luat"]):
            return "Luật Phòng chống ma tuý", year
        elif any(kw in source_clean for kw in ["hinh-su", "bo-luat"]):
            return "Bộ luật Hình sự", year
        elif "nghi-dinh" in source_clean or "nd-cp" in source_clean:
            return "Nghị định CP", year
        else:
            return source_clean.replace("_", " ").title(), year
    elif doc_type == "news":
        if "vnexpress" in source_clean:
            return "VnExpress", year
        elif "tuoitre" in source_clean or "tuoi-tre" in source_clean:
            return "Tuổi Trẻ", year
        elif "thanhnien" in source_clean:
            return "Thanh Niên", year
        elif "tienphong" in source_clean:
            return "Tiền Phong", year
        else:
            return "Báo điện tử", year
    
    return source_clean.replace("_", " ").title(), year


# Trong hàm format_context() của task10_generation.py:

def format_context(chunks: list[dict]) -> str:
    """Format chunks thành context prompt-friendly."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk.get("metadata", {})
        source = meta.get("source", "unknown")  # raw filename
        doc_type = meta.get("type", "unknown")
        score = chunk.get("score", 0)
        
        name, year = _get_citation_label(source, doc_type)
        
        # ✅ QUAN TRỌNG: Include BOTH readable name AND raw filename
        # Test kiểm tra 'luat-phong-chong-ma-tuy' nên phải có raw source
        parts.append(
            f"[DOC_{i}] [Nguồn: {name} | File: {source} | Loại: {doc_type} | Score: {score:.2f} | Năm: {year}]\n"
            f"{chunk['content'].strip()}\n"
        )
    
    return "\n---\n".join(parts)


# ===========================================================================
# LLM CLIENT (Gemini Free Tier)
# ===========================================================================
def _call_gemini(system_prompt: str, user_message: str) -> str:
    """Call Google Gemini API using NEW sdk: google.genai"""
    try:
        # ✅ Dùng package mới
        from google import genai
        from google.genai import types
        
        client = genai.Client(api_key=GEMINI_API_KEY)
        
        # ✅ Model name chính xác cho free tier
        model_name = "gemini-2.0-flash"  # Hoặc "gemini-1.5-flash-001"
        
        # Build content
        contents = [
            {"role": "user", "parts": [{"text": f"{system_prompt}\n\n{user_message}"}]}
        ]
        
        # Generate với config
        response = client.models.generate_content(
            model=model_name,
            contents=contents,
            config=types.GenerateContentConfig(
                temperature=TEMPERATURE,
                top_p=TOP_P,
                max_output_tokens=MAX_TOKENS,
            )
        )
        
        return response.text.strip()
        
    except ImportError:
        print("⚠️ google.genai not installed. Run: pip install -U google-genai")
        return "Error: Please install new SDK: pip install -U google-genai"
        
    except Exception as e:
        error_msg = str(e).lower()
        if "api key" in error_msg or "authentication" in error_msg:
            print("⚠️ Gemini API auth failed. Check GEMINI_API_KEY in .env")
        elif "quota" in error_msg or "rate limit" in error_msg:
            print("⚠️ Gemini API rate limited. Free tier: 15 RPM, 1500 RPD")
        elif "not found" in error_msg or "404" in error_msg:
            print("⚠️ Model not found. Trying fallback model...")
            # Thử model khác
            try:
                from google import genai
                client = genai.Client(api_key=GEMINI_API_KEY)
                response = client.models.generate_content(
                    model="gemini-1.5-pro-001",  # Fallback model
                    contents=[{"role": "user", "parts": [{"text": f"{system_prompt}\n\n{user_message}"}]}],
                )
                return response.text.strip()
            except:
                pass
        else:
            print(f"⚠️ Gemini API error: {type(e).__name__}: {e}")
        return f"Lỗi kết nối LLM: {str(e)[:100]}..."


def _call_llm_fallback(system_prompt: str, user_message: str) -> str:
    """Fallback: simple keyword-based answer."""
    # Extract question
    if "Câu hỏi:" in user_message:
        question = user_message.split("Câu hỏi:")[-1].strip()
    else:
        question = user_message
    
    # Extract context (between "Context:" and "---\n\nCâu hỏi:")
    if "Context:\n" in user_message and "\n\n---\n\nCâu hỏi:" in user_message:
        context = user_message.split("Context:\n")[1].split("\n\n---\n\nCâu hỏi:")[0]
    else:
        context = user_message
    
    # Simple keyword match + citation
    tokens = tokenize(question)
    sentences = []
    
    for line in context.split('\n'):
        if len(line.strip()) > 50 and not line.startswith('[DOC_'):
            if any(kw.lower() in line.lower() for kw in tokens[:5]):
                # Extract citation
                cite_match = re.search(r'\[Nguồn:\s*([^\|]+)\s*\|\s*Năm:\s*([^\]]+)\]', line)
                if cite_match:
                    name, year = cite_match.groups()
                    clean_line = re.sub(r'\[DOC_\d+\].*?\]\n?', '', line).strip()
                    sentences.append(f"{clean_line} [{name.strip()}, {year.strip()}]")
    
    if not sentences:
        return "Tôi không thể xác minh thông tin này từ nguồn hiện có."
    
    answer = "Dựa trên các tài liệu hiện có:\n\n"
    for sent in sentences[:5]:
        answer += f"• {sent}\n"
    
    return answer


def _call_llm(system_prompt: str, user_message: str) -> str:
    """Unified LLM call: try Gemini → fallback."""
    if GEMINI_API_KEY:
        return _call_gemini(system_prompt, user_message)
    else:
        print("⚠️ GEMINI_API_KEY not set. Using fallback keyword-based answer.")
        return _call_llm_fallback(system_prompt, user_message)


# ===========================================================================
# MAIN FUNCTION: generate_with_citation
# ===========================================================================
def generate_with_citation(query: str, top_k: int = TOP_K_GENERATION) -> dict:
    """
    Task 10: End-to-end RAG generation with citations.
    """
    print(f"🤖 Generating answer for: '{query}'")
    
    # Step 1: Retrieve
    print("  ├─→ Retrieving context...")
    chunks = retrieve(query, top_k=top_k)
    
    if not chunks:
        print("  └─⚠️ No relevant chunks found")
        return {
            "answer": "Tôi không thể xác minh thông tin này từ nguồn hiện có.",
            "sources": [],
            "retrieval_source": "none",
            "context_used": 0,
            "query": query
        }
    
    print(f"  │   ✓ Retrieved {len(chunks)} chunks")
    
    # Step 2: Reorder
    reordered = reorder_for_llm(chunks)
    
    # Step 3: Format context
    context = format_context(reordered)
    
    # Step 4: Build prompt
    user_message = f"Context:\n{context}\n\n---\n\nCâu hỏi: {query}"
    
    # Step 5: Call LLM
    print("  ├─→ Calling LLM (Gemini 1.5 Flash)...")
    answer = _call_llm(SYSTEM_PROMPT, user_message)
    
    # Step 6: Return result
    result = {
        "answer": answer,
        "sources": [
            {
                "source": c["metadata"].get("source"),
                "type": c["metadata"].get("type"),
                "score": c.get("score"),
                "heading": c.get("heading", c["metadata"].get("title", "N/A"))
            }
            for c in chunks
        ],
        "retrieval_source": chunks[0].get("source", "hybrid"),
        "context_used": len(chunks),
        "query": query
    }
    
    print(f"  └─✓ Generated answer ({len(answer)} chars)")
    return result


# ===========================================================================
# TEST BLOCK (Consolidated - chỉ 1 __main__)
# ===========================================================================
if __name__ == "__main__":
    print("="*70)
    print("🤖 TASK 10: RAG GENERATION WITH CITATION")
    print("="*70)
    print(f"GEMINI_API_KEY set: {bool(GEMINI_API_KEY)}")
    print(f"Model: gemini-1.5-flash (free tier: 15 RPM, 1500 RPD)")
    print(f"Params: temp={TEMPERATURE}, top_p={TOP_P}, top_k={TOP_K_GENERATION}")
    print()
    
    # Test queries
    test_queries = [
        "Hình phạt cho tội tàng trữ trái phép chất ma tuý theo Điều 249 là gì?",
        "Nghệ sĩ nào bị bắt vì sử dụng ma tuý năm 2024?",
        "Luật Phòng chống ma tuý quy định gì về cai nghiện bắt buộc?",
    ]
    
    for idx, query in enumerate(test_queries, 1):
        print(f"\n[{idx}/{len(test_queries)}] ❓ Query: '{query}'")
        print("-"*60)
        
        result = generate_with_citation(query, top_k=5)
        
        # Display answer
        print(f"\n📝 ANSWER:")
        print(result["answer"])
        
        # Display sources
        if result["sources"]:
            print(f"\n📚 SOURCES USED ({result['context_used']} chunks):")
            for i, src in enumerate(result["sources"], 1):
                print(f"  [{i}] {src['source']} ({src['type']}) | Score: {src['score']:.3f}")
        
        print(f"\n🔗 Retrieval: {result['retrieval_source']}")
    
    # Bonus: Demo reorder
    print("\n" + "="*70)
    print("🎁 BONUS: Lost in the Middle Prevention Demo")
    print("="*70)
    dummy = [
        {"content": f"Chunk {i}", "score": 1.0 - i*0.1, "metadata": {}} 
        for i in range(1, 6)
    ]
    reordered = reorder_for_llm(dummy)
    print(f"Before: {[c['content'] for c in dummy]}")
    print(f"After:  {[c['content'] for c in reordered]}")
    print("→ Chunk quan trọng nhất ở đầu/cuối, ít quan trọng ở giữa")
    
    print("\n" + "="*70)
    print("✅ Task 10 COMPLETED!")
    print("\n💡 Nếu chưa có Gemini API key:")
    print("   1. Truy cập: https://aistudio.google.com/app/apikey")
    print("   2. Đăng nhập Google → Create API key")
    print("   3. Thêm vào .env: GEMINI_API_KEY=AIzaSy...")
    print("   4. Cài SDK: pip install google-generativeai")
    print("   5. Chạy lại script để dùng LLM thật!")