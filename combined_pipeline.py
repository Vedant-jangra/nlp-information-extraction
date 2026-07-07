import os
# pyrefly: ignore [missing-import]
import torch
# pyrefly: ignore [missing-import]
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline

def get_latest_checkpoint(model_dir="./mil-ner-model"):
    """Helper to find the most recently trained model checkpoint."""
    checkpoints = [os.path.join(model_dir, d) for d in os.listdir(model_dir) if d.startswith("checkpoint")]
    return max(checkpoints, key=os.path.getmtime)

def run_combined_pipeline(query):
    # ==========================================
    # 1. RAG Retrieval Phase
    # ==========================================
    print(f"\n[1] Searching Intelligence Database for: '{query}'")
    
    embed_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"}
    )
    
    vectorstore = Chroma(
        persist_directory="./chroma_db",
        embedding_function=embed_model
    )
    
    # Retrieve top 2 most relevant documents
    retrieved_docs = vectorstore.similarity_search(query, k=2)
    print(f"    -> Found {len(retrieved_docs)} relevant documents.\n")

    # ==========================================
    # 2. NER Extraction Phase
    # ==========================================
    print("[2] Loading Custom NER Model to extract entities...")
    latest_checkpoint = get_latest_checkpoint()
    
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = AutoModelForTokenClassification.from_pretrained(latest_checkpoint)
    
    # Using the transformers pipeline with 'simple' aggregation makes it 
    # automatically join sub-words (like '101' and '##st' into '101st')
    # We pass device=-1 to ensure it runs on CPU, avoiding CUDA architecture mismatch errors
    ner_pipeline = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple", device=-1)

    # ==========================================
    # 3. Combine and Display
    # ==========================================
    for i, doc in enumerate(retrieved_docs):
        print(f"\n--- Document {i+1} ---")
        text = doc.page_content
        print(f"TEXT:\n{text}\n")
        
        # Run the NER pipeline on the document's text
        entities = ner_pipeline(text)
        
        print("EXTRACTED MILITARY ENTITIES:")
        if not entities:
            print("  (None detected)")
        else:
            for entity in entities:
                # The pipeline returns dictionaries with 'entity_group' and 'word'
                label = entity.get('entity_group', 'UNKNOWN')
                word = entity.get('word', '')
                score = entity.get('score', 0.0)
                print(f"  - [{label}] : {word} (Confidence: {score:.2f})")
                
if __name__ == "__main__":
    # Test query
    sample_query = "reports of military units and weapons"
    run_combined_pipeline(sample_query)
