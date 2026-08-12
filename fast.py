# rag_gemini_api.py
# FastAPI RAG Chatbot using FAISS + Google Gemini (NCO 2015 dataset)

import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
import google.generativeai as genai
from huggingface_hub import login

# ===========================
# 1️⃣ Load Environment + Configure Models
# ===========================
load_dotenv()

GEMINI_API_KEY = os.getenv("GOOGLE_API_KEY")
HF_TOKEN = os.getenv("HF_TOKEN")

login(token=HF_TOKEN)

if not GEMINI_API_KEY:
    raise ValueError("❌ Missing GEMINI_API_KEY in environment")

genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel("gemini-1.5-flash")
# gemini-2.0-flash-exp


# ===========================
# 2️⃣ Initialize FastAPI
# ===========================
app = FastAPI(
    title="NCO 2015 RAG Chatbot API",
    description="Retrieval-Augmented Generation API for NCO 2015 dataset using FAISS + Gemini",
    version="1.0.0",
)

# ===========================
# 3️⃣ Load FAISS Vector Store
# ===========================
print("🔍 Loading FAISS index...")

embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = FAISS.load_local(
    "faiss_index",
    embedding_model,
    allow_dangerous_deserialization=True
)

print("✅ FAISS index loaded successfully")

# ===========================
# 4️⃣ Request / Response Models
# ===========================
class QueryRequest(BaseModel):
    question: str
    k: int = 5

class QueryResponse(BaseModel):
    answer: str
    context: list[str]

# ===========================
# 5️⃣ Core RAG Function
# ===========================
def rag_query(question: str, k: int = 5):
    results = vectorstore.similarity_search(question, k=k)
    context = "\n\n".join([doc.page_content for doc in results])

    prompt = f"""
You are an expert assistant trained on the **National Classification of Occupations (NCO) 2015** dataset.
Your task is to provide accurate information about occupation titles, NCO codes, and descriptions
based only on the provided context.

Follow these instructions carefully:
1. Always use factual information from the context.
2. If a specific occupation code or title is not clearly available, respond with:
   "I couldn’t find this occupation in the NCO 2015 dataset."
3. When answering, provide structured, factual output in the following format:

**Occupation:** ###<Exact job title>  
**NCO Code:** ###<Code number>  

If multiple related codes exist, list all possible matches clearly.

---

📘 **Context from NCO 2015:**
{context}

🧭 **User Question:**
{question}

💬 **Answer:**
"""
    response = model.generate_content(prompt)
    return response.text, [doc.page_content for doc in results]

# ===========================
# 6️⃣ API Endpoints
# ===========================

@app.get("/")
async def root():
    return {"message": "NCO 2015 RAG Chatbot API is running!"}

@app.post("/query", response_model=QueryResponse)
async def query_rag(req: QueryRequest):
    try:
        answer, context = rag_query(req.question, k=req.k)
        return QueryResponse(answer=answer, context=context)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ===========================
# 7️⃣ Run with:
# ===========================
# uvicorn rag_gemini_api:app --host 0.0.0.0 --port 8000
