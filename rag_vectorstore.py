from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from rag_pipeline import load_and_chunk_documents

def build_vector_store():
    # 1. Load the chunks from the previous step
    docs_dir = "./documents"
    chunks = load_and_chunk_documents(docs_dir)
    
    if not chunks:
        print("Cannot build vector store: No document chunks available.")
        return None

    # 2. Initialize the Embedding Model
    print("Loading embedding model...")
    embed_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"} # Change to "cuda" if you have an Nvidia GPU
    )
    
    # 3. Embed the chunks and save them to ChromaDB
    print("Embedding chunks and building ChromaDB...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embed_model,
        persist_directory="./chroma_db"
    )
    
    print("Vector store successfully built and saved to './chroma_db'!")
    return vectorstore

if __name__ == "__main__":
    build_vector_store()
