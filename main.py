import numpy as np
import faiss
import os
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
from google import genai

# ================= CONFIG =================
PDF_PATH = "The Intelligent Investor.pdf"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
TOP_K = 5

# ================= API KEY =================
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("❌ GOOGLE_API_KEY not set. Fix your environment variables.")

client = genai.Client(api_key=api_key)

# ================= LOAD PDF =================
def load_pdf(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"❌ PDF not found: {path}")

    reader = PdfReader(path)
    text = ""

    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted

    if len(text.strip()) == 0:
        raise ValueError("❌ PDF text extraction failed.")

    return text

# ================= CHUNKING =================
def chunk_text(text, chunk_size=800, overlap=100):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap

    return chunks

# ================= EMBEDDINGS =================
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

def create_embeddings(chunks):
    return np.array(embedding_model.encode(chunks))

# ================= FAISS INDEX =================
def create_index(embeddings):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index

# ================= RETRIEVAL =================
def retrieve(query, index, chunks, k=5):
    query_emb = embedding_model.encode([query])
    D, I = index.search(np.array(query_emb), k)
    return [chunks[i] for i in I[0]]

# ================= GENERATION =================
def generate_answer(query, context):
    prompt = f"""
You are an expert assistant.

Rules:
- Answer ONLY using the context
- Combine information from multiple parts
- Explain clearly in 2–4 sentences
- If not found, say: "Not found in document"

Context:
{context}

Question:
{query}
"""

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )
        return response.text
    except Exception as e:
        return f"❌ Generation error: {str(e)}"

# ================= MAIN =================
def main():
    print("\n" + "="*70)
    print("RAG SYSTEM - STOCK MARKET & INVESTMENT ANALYSIS")
    print("="*70)

    # Step 1: Load PDF
    print("\n[STEP 1] Loading PDF...")
    text = load_pdf(PDF_PATH)
    print(f"✓ Loaded. Characters: {len(text)}")

    # Step 2: Chunking
    print("\n[STEP 2] Chunking text...")
    chunks = chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)
    print(f"✓ Total chunks: {len(chunks)}")

    # Step 3: Embeddings
    print("\n[STEP 3] Creating embeddings...")
    embeddings = create_embeddings(chunks)
    print(f"✓ Shape: {embeddings.shape}")

    # Step 4: FAISS
    print("\n[STEP 4] Creating index...")
    index = create_index(embeddings)
    print("✓ FAISS index ready")

    # Step 5: Sample debug
    print("\n[DEBUG] Sample chunk:")
    print(chunks[0][:300], "...")

    # Step 6: Queries
    questions = [
        "how to deal with brokerage houses?",
        "what is theory of diversification?",
        "how to become intelligent investor?",
        "how to do business valuation?",
        "what is putting all eggs in one basket analogy?"
    ]

    print("\n" + "="*70)
    print("[QUERY EXECUTION]")
    print("="*70)

    for i, q in enumerate(questions, 1):
        print("\n" + "-"*50)
        print(f"Q{i}: {q}")

        retrieved_chunks = retrieve(q, index, chunks, TOP_K)
        context = "\n".join(retrieved_chunks)

        print("\n[Context Preview]")
        print(context[:500], "...")

        answer = generate_answer(q, context)

        print("\n[Answer]")
        print(answer)

# ================= RUN =================
if __name__ == "__main__":
    main()