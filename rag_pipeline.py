import os
from langchain_community.document_loaders import CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_and_chunk_documents(docs_directory):
    # Ensure the directory exists so the loader doesn't crash
    os.makedirs(docs_directory, exist_ok=True)
    
    # 1. Load the 50k CSV dataset
    csv_path = os.path.join(docs_directory, "intelligence_corpus_50k.csv")
    print(f"Loading documents from {csv_path}...")
    
    if not os.path.exists(csv_path):
        print(f"Warning: No CSV found at {csv_path}. Please run download_50k_reports.py first.")
        return []
        
    loader = CSVLoader(
        file_path=csv_path,
        source_column="text"
    )
    raw_docs = loader.load()
    
    print(f"Loaded {len(raw_docs)} documents.")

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
