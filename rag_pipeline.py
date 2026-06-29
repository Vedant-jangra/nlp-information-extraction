import os
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_and_chunk_documents(docs_directory):
    # Ensure the directory exists so the loader doesn't crash
    os.makedirs(docs_directory, exist_ok=True)
    
    # 1. Load all PDFs from the specified directory
    print(f"Loading PDFs from {docs_directory}...")
    loader = DirectoryLoader(
        docs_directory, 
        glob="**/*.pdf", 
        loader_cls=PyPDFLoader
    )
    raw_docs = loader.load()
    
    if not raw_docs:
        print(f"Warning: No PDF documents found in {docs_directory}. Please add some PDFs to test RAG.")
        return []
    
    print(f"Loaded {len(raw_docs)} document pages.")

    # 2. Split the documents into manageable chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=512,      # Target size of ~128-150 tokens
        chunk_overlap=64,    # Overlap to prevent cutting sentences in half
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    
    chunks = splitter.split_documents(raw_docs)
    print(f"Total chunks created: {len(chunks)}")
    
    return chunks

if __name__ == "__main__":
    # Create a dummy directory to prevent errors when testing
    docs_dir = "./documents"
    load_and_chunk_documents(docs_dir)
