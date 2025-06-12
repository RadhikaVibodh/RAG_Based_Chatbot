import os
import shutil
import pandas as pd
from PyPDF2 import PdfReader
from docx import Document as DocxDocument
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

# ----- CONFIG -----
STRUCTURED_FOLDER = "./data/structured"
UNSTRUCTURED_FOLDER = "./data/unstructured"
VECTOR_STORE_DIR = "./vector_store"
COLLECTION_NAME = "pump_docs_combined"
EMBEDDING_MODEL_NAME = "mxbai-embed-large"
# -------------------

# Force rebuild: Delete previous vector store if it exists
if os.path.exists(VECTOR_STORE_DIR):
    shutil.rmtree(VECTOR_STORE_DIR)

# Initialize embedding model
embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL_NAME)

# Function to extract text from PDF
def extract_text_from_pdf(file_path):
    text = ""
    reader = PdfReader(file_path)
    for page in reader.pages:
        text += page.extract_text() or ""
    return text.strip()

# Function to extract text from DOCX
def extract_text_from_docx(file_path):
    doc = DocxDocument(file_path)
    return "\n".join([para.text for para in doc.paragraphs]).strip()

# Function to extract structured Q&A from CSV
def extract_documents_from_csv(file_path):
    df = pd.read_csv(file_path)
    documents = []
    for i, row in df.iterrows():
        content = row.get("tags", "") + "\n" + row.get("answer", "")
        metadata = {
            "question": row.get("question", ""),
            "confidence_level": row.get("confidence_level", ""),
            "source": os.path.basename(file_path)
        }
        documents.append(Document(page_content=content.strip(), metadata=metadata, id=str(i)))
    return documents

# Gather all documents from both folders
documents = []
for folder in [STRUCTURED_FOLDER, UNSTRUCTURED_FOLDER]:
    if not os.path.isdir(folder):
        continue
    for filename in os.listdir(folder):
        file_path = os.path.join(folder, filename)
        if filename.endswith(".pdf"):
            text = extract_text_from_pdf(file_path)
            if text:
                documents.append(Document(page_content=text, metadata={"source": filename}))
        elif filename.endswith(".docx"):
            text = extract_text_from_docx(file_path)
            if text:
                documents.append(Document(page_content=text, metadata={"source": filename}))
        elif filename.endswith(".csv"):
            documents.extend(extract_documents_from_csv(file_path))

# Create vector store
vector_store = Chroma(
    collection_name=COLLECTION_NAME,
    persist_directory=VECTOR_STORE_DIR,
    embedding_function=embeddings
)

# Embed and store
ids = [str(i) for i in range(len(documents))]
vector_store.add_documents(documents=documents, ids=ids)
vector_store.persist()
print(f"✅ Ingested {len(documents)} documents into collection: {COLLECTION_NAME}")
