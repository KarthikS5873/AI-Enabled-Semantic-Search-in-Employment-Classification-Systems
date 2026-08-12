import fitz  # PyMuPDF
import pdfplumber
from tqdm import tqdm
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
import os


# === 1. EXTRACT TEXT AND TABLES PAGE-BY-PAGE ===
def extract_pdf_content(file_path):
    all_pages = []
    with pdfplumber.open(file_path) as pdf:
        for i, page in enumerate(tqdm(pdf.pages, desc="Extracting PDF pages")):
            text = page.extract_text() or ""
            tables = page.extract_tables() or []
            table_texts = []
            for table in tables:
                table_text = "\n".join([", ".join([str(cell) if cell is not None else "" for cell in row]) for row in table if row])
                table_texts.append(table_text)
            combined_text = text + "\n\n" + "\n\n".join(table_texts)
            all_pages.append({
                "page_num": i + 1,
                "content": combined_text
            })
    return all_pages


# === 2. CHUNK TEXT ===
def chunk_documents(pages, source_name):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = []
    for page in tqdm(pages, desc="Chunking text"):
        texts = splitter.split_text(page["content"])
        for i, t in enumerate(texts):
            if t.strip():
                chunks.append(
                    Document(
                        page_content=t,
                        metadata={"source": source_name, "page": page["page_num"], "chunk": i}
                    )
                )
    return chunks


# === 3. CREATE EMBEDDINGS ===
# Use smaller, faster MiniLM model (great for large-scale PDFs)
embedding_model = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)


# === 4. BUILD OR UPDATE FAISS INDEX ===
def build_vector_store(docs, persist_path="faiss_index"):
    if os.path.exists(persist_path):
        print("📂 Existing FAISS index found. Loading and updating...")
        db = FAISS.load_local(persist_path, embedding_model, allow_dangerous_deserialization=True)
        db.add_documents(docs)
    else:
        print("🆕 Creating new FAISS index...")
        db = FAISS.from_documents(docs, embedding_model)
    
    # Save index (two parts: FAISS binary + metadata)
    db.save_local(persist_path)
    print(f"✅ Vector store saved at: {persist_path}")
    return db


# === 5. RUN ===
pdf_path = '/Users/gokulganesh d/Downloads/NCO - 2015.pdf'  # Replace with your file path
pages = extract_pdf_content(pdf_path)
chunks = chunk_documents(pages, source_name=os.path.basename(pdf_path))
vector_db = build_vector_store(chunks)
# C:\Users\gokulganesh d\Downloads