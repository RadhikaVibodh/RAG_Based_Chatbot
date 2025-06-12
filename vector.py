from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

retriever = None

VECTOR_STORE_PATH = "vector_store"
COLLECTION_NAME = "pump_docs_combined"

# Only load retriever from pre-built vector store

def get_retriever():
    global retriever
    if retriever is None:
        embeddings = OllamaEmbeddings(model="mxbai-embed-large")
        vector_store = Chroma(
            collection_name= COLLECTION_NAME,
            persist_directory=VECTOR_STORE_PATH,
            embedding_function=embeddings
        )
        retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    return retriever
