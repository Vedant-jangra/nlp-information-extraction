from datasets import load_dataset
import pandas as pd
import os

def download_data():
    print("Downloading 50,000 real news articles from HuggingFace (ag_news)...")
    # 'ag_news' has 120,000 training examples. We will take the first 50,000.
    dataset = load_dataset("fancyzhx/ag_news", split="train[:50000]")
    
    df = pd.DataFrame(dataset)
    # df has columns: 'text', 'label'
    
    # We just need the text
    df = df[['text']]
    
    os.makedirs('documents', exist_ok=True)
    out_path = 'documents/intelligence_corpus_50k.csv'
    df.to_csv(out_path, index=False)
    print(f"Successfully saved 50,000 articles to {out_path}")

if __name__ == "__main__":
    download_data()
