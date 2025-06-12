# build_vector_store.py
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader, UnstructuredWordDocumentLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from pathlib import Path
import pandas as pd
import os, shutil

# Config
STRUCTURED_CSV_PATH = "data/structured/augmented_info.csv"
UNSTRUCTURED_DOCS_FOLDER = "data/unstructured"
VECTOR_STORE_PATH = "vector_store"

# Clear existing store
if os.path.exists(VECTOR_STORE_PATH):
    shutil.rmtree(VECTOR_STORE_PATH)

# Set up embeddings
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

# Load structured data
structured_docs = []
df = pd.read_csv(STRUCTURED_CSV_PATH)
for _, row in df.iterrows():
    content = f"{row['tags']} {row['answer']}"
    metadata = {"question": row["question"], "confidence_level": row.get("confidence_level", "N/A")}
    structured_docs.append(Document(page_content=content, metadata=metadata))

# Load unstructured documents
loader = DirectoryLoader(
    UNSTRUCTURED_DOCS_FOLDER,
    glob="**/*",
    loader_cls=lambda p: (
        PyPDFLoader(p) if Path(p).suffix == ".pdf" else
        TextLoader(p, encoding="utf-8") if Path(p).suffix == ".txt" else
        UnstructuredWordDocumentLoader(p) if Path(p).suffix in [".doc", ".docx"] else
        None
    ),
    recursive=True
)

raw_unstructured_docs = loader.load()
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
split_unstructured_docs = text_splitter.split_documents(raw_unstructured_docs)

# Combine and create vector store
all_docs = structured_docs + split_unstructured_docs
vector_store = Chroma(
    collection_name="pump_docs_combined",
    persist_directory=VECTOR_STORE_PATH,
    embedding_function=embeddings
)
vector_store.add_documents(all_docs)

print("Vector store built and saved.")