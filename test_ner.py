from transformers import AutoTokenizer, AutoModelForTokenClassification
import torch

# Path to the latest checkpoint. You can also pick a specific one like "checkpoint-564"
# We'll use the latest one available in the directory.
import os
model_dir = "./mil-ner-model"
checkpoints = [os.path.join(model_dir, d) for d in os.listdir(model_dir) if d.startswith("checkpoint")]
latest_checkpoint = max(checkpoints, key=os.path.getmtime)

print(f"Loading model from {latest_checkpoint}...")

# 1. Load the tokenizer and the fine-tuned model
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
model = AutoModelForTokenClassification.from_pretrained(latest_checkpoint)

def extract_entities(text):
    # 2. Tokenize the input text
    inputs = tokenizer(text, return_tensors="pt", truncation=True)
    
    # 3. Get model predictions
    with torch.no_grad():
        outputs = model(**inputs)
    
    # 4. Process the predictions
    predictions = torch.argmax(outputs.logits, dim=2)
    
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    predicted_label_ids = predictions[0].tolist()
    
    # Map label IDs back to human-readable strings using the model's config
    id2label = model.config.id2label
    
    print(f"\nAnalyzing text: '{text}'")
    print("-" * 50)
    
    for token, label_id in zip(tokens, predicted_label_ids):
        # We skip special tokens like [CLS] and [SEP]
        if token not in ["[CLS]", "[SEP]"]:
            label = id2label[label_id]
            # Only print if it's not "O" (Outside of any entity)
            if label != "O":
                print(f"{token}: {label}")

if __name__ == "__main__":
    # 5. Test with some arbitrary sentences
    test_sentences = [
        "The 101st Airborne deployed HIMARS near Kyiv .",
        "General Valery Zaluzhny ordered the 5th Fleet to patrol the Black Sea ."
    ]
    
    for sentence in test_sentences:
        extract_entities(sentence)
