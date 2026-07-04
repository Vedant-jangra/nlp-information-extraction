from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

def test_query():
    print("Loading embedding model...")
    embed_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"batch_size": 128}
    )
    
    print("Loading ChromaDB vector store...")
    vectorstore = Chroma(
        persist_directory="./chroma_db",
        embedding_function=embed_model
    )
    
    query = "military intelligence report"
    print(f"Querying for: '{query}'...")
    
    import time
    start_time = time.time()
    results = vectorstore.similarity_search(query, k=3)
    end_time = time.time()
    
    print(f"Query completed in {end_time - start_time:.4f} seconds.")
    
    if not results:
        print("No results found.")
        return
        
    for i, doc in enumerate(results):
        print(f"\n--- Result {i+1} ---")
        print(doc.page_content)
        
if __name__ == "__main__":
    test_query()
