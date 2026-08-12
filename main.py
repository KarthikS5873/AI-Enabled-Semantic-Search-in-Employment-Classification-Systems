# rag_ollama_app.py
# Streamlit RAG Chatbot using FAISS + Ollama (Offline)
# Dataset: NCO 2015

import streamlit as st
import ollama
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

# ===========================
# 1️⃣ Streamlit Config
# ===========================
st.set_page_config(
    page_title="NCO 2015 RAG Assistant (Offline)",
    layout="centered"
)

st.title("🔍 NCO 2015 Code Lookup Assistant (Offline)")
st.write("Ask occupation titles, job codes, or descriptions from the NCO 2015 dataset.")

# ===========================
# 2️⃣ Load FAISS Vector Store
# ===========================
@st.cache_resource(show_spinner=True)
def load_vectorstore():
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )
    db = FAISS.load_local(
        "faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )
    return db

vectorstore = load_vectorstore()

# ===========================
# 3️⃣ RAG Query Function (Ollama)
# ===========================
def rag_query(question: str, k: int = 5):
    results = vectorstore.similarity_search(question, k=k)

    if not results:
        return "I couldn’t find this occupation in the NCO 2015 dataset."

    # Limit context to save memory
    context = "\n\n".join(
        [doc.page_content[:500] for doc in results]
    )

    prompt = f"""
You are an expert assistant trained on the National Classification of Occupations (NCO) 2015.
Use ONLY the context below to answer.

Context:
{context}

Question:
{question}

Answer strictly in this format:

Occupation:
NCO Code:
"""

    response = ollama.chat(
        model="phi3:mini",
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    return response["message"]["content"]

# ===========================
# 4️⃣ Session State
# ===========================
if "answer" not in st.session_state:
    st.session_state.answer = ""

# ===========================
# 5️⃣ UI Input
# ===========================
user_query = st.text_input(
    "💬 Enter your question:",
    placeholder="Example: What is the NCO 2015 code for Manager, Horticulture Farm?"
)

if st.button("Search") and user_query:
    with st.spinner("Searching the NCO 2015 dataset..."):
        st.session_state.answer = rag_query(user_query)

# ===========================
# 6️⃣ Output
# ===========================
if st.session_state.answer:
    st.markdown("### 💡 Bot’s Answer:")
    st.write(st.session_state.answer)

    with st.expander("📖 View retrieved context"):
        docs = vectorstore.similarity_search(user_query, k=3)
        for i, doc in enumerate(docs, start=1):
            st.markdown(f"**Document {i}:**")
            st.write(doc.page_content[:500])


















































































































# # rag_gemini_app.py
# # Streamlit RAG Chatbot using FAISS + Google Gemini (Optimized for NCO 2015 dataset)

# import os
# import streamlit as st
# from langchain_community.vectorstores import FAISS
# from langchain_community.embeddings import HuggingFaceEmbeddings
# import google.generativeai as genai
# from huggingface_hub import login
# from dotenv import load_dotenv
# load_dotenv()

# login(token=os.getenv("HF_TOKEN"))

# # ===========================
# # 1️⃣ Configuration
# # ===========================
# st.set_page_config(page_title="🔍 NCO 2015 RAG Chatbot", layout="centered")

# # Use your Gemini API key (store it securely or set as env variable)
# genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# # Load Gemini model

# # model = genai.GenerativeModel("gemini-2.0-flash-exp")
# model = genai.GenerativeModel("gemini-1.5-flash")


# # ===========================
# # 2️⃣ Load FAISS Vector Store
# # ===========================
# @st.cache_resource(show_spinner=True)
# def load_vectorstore():
#     embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
#     db = FAISS.load_local(
#         "faiss_index",
#         embedding_model,
#         allow_dangerous_deserialization=True
#     )
#     return db

# vectorstore = load_vectorstore()

# # ===========================
# # 3️⃣ Define Domain-Specific RAG Query Function
# # ===========================
# def rag_query(question: str, k: int = 5):
#     results = vectorstore.similarity_search(question, k=k)
#     context = "\n\n".join([doc.page_content for doc in results])

#     prompt = f"""
# You are an expert assistant trained on the **National Classification of Occupations (NCO) 2015** dataset.
# Your task is to provide accurate information about occupation titles, NCO codes, and descriptions
# based only on the provided context.

# Follow these instructions carefully:
# 1. Always use factual information from the context.
# 2. If a specific occupation code or title is not clearly available, respond with:
#    "I couldn’t find this occupation in the NCO 2015 dataset."
# 3. When answering, provide structured, factual output in the following format:

# **Occupation:** ###<Exact job title>  \n
# **NCO Code:** ###<Code number>  

# If multiple related codes exist, list all possible matches clearly.

# ---

# 📘 **Context from NCO 2015:**
# {context}

# 🧭 **User Question:**
# {question}

# 💬 **Answer:**
# """
#     response = model.generate_content(prompt)
#     return response.text

# # ===========================
# # 4️⃣ Streamlit App Layout
# # ===========================
# st.title("NCO 2015 Code Lookup Assistant")
# st.write("Ask about occupation titles, job codes, or descriptions from the NCO 2015 dataset.")

# # Chat input
# user_query = st.text_input("💬 Enter your question:", placeholder="Example: What is the NCO 2015 code for Manager, Horticulture Farm?")

# if st.button("Search") or user_query:
#     with st.spinner("Searching the NCO 2015 dataset..."):
#         answer = rag_query(user_query)
#     st.markdown("### 💡 Bot’s Answer:")
#     st.write(answer)

#     # Optional: Show retrieved context
#     with st.expander("📖 View retrieved document context"):
#         results = vectorstore.similarity_search(user_query, k=3)
#         for i, doc in enumerate(results, start=1):
#             print(i)
