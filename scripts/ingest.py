import os
import pandas as pd
from PyPDF2 import PdfReader
from docx import Document as DocxDocument
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

# Define paths
DATA_FOLDER = "./data"
VECTOR_STORE_DIR = "./vector_store"
COLLECTION_NAME = "augmented_info"

# Initialize embedding model
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

# Function to extract text from PDF
def extract_text_from_pdf(file_path):
    text = ""
    reader = PdfReader(file_path)
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text

# Function to extract text from DOCX
def extract_text_from_docx(file_path):
    doc = DocxDocument(file_path)
    return "\n".join([para.text for para in doc.paragraphs])

# Function to extract from CSV (assumes question-answer-tag format)
def extract_documents_from_csv(file_path):
    df = pd.read_csv(file_path)
    documents = []
    for i, row in df.iterrows():
        content = row.get("tags", "") + "\n" + row.get("answer", "")
        metadata = {"question": row.get("question", ""), "confidence_level": row.get("confidence_level", "")}
        documents.append(Document(page_content=content, metadata=metadata, id=str(i)))
    return documents

# Collect all documents
documents = []

for filename in os.listdir(DATA_FOLDER):
    file_path = os.path.join(DATA_FOLDER, filename)
    if filename.endswith(".pdf"):
        text = extract_text_from_pdf(file_path)
        documents.append(Document(page_content=text, metadata={"source": filename}))
    elif filename.endswith(".docx"):
        text = extract_text_from_docx(file_path)
        documents.append(Document(page_content=text, metadata={"source": filename}))
    elif filename.endswith(".csv"):
        documents.extend(extract_documents_from_csv(file_path))

# Create vector store and add documents
vector_store = Chroma(
    collection_name=COLLECTION_NAME,
    persist_directory=VECTOR_STORE_DIR,
    embedding_function=embeddings
)

# Check if already populated
if not os.path.exists(os.path.join(VECTOR_STORE_DIR, "index")):
    ids = [str(i) for i in range(len(documents))]
    vector_store.add_documents(documents=documents, ids=ids)
    print(f"Added {len(documents)} documents to vector store.")
else:
    print("Vector store already exists. Skipping ingestion.")