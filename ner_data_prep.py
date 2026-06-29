from datasets import load_dataset
from transformers import AutoTokenizer

# 1. Define the model checkpoint we are using
model_checkpoint = "distilbert-base-uncased"

# 2. Load the tokenizer associated with this model
tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)

# 3. Define our custom entity schema labels
label_list = [
    "O", 
    "B-MIL-UNIT", "I-MIL-UNIT", 
    "B-WEAPON", "I-WEAPON", 
    "B-LOCATION", "I-LOCATION", 
    "B-PERSON", "I-PERSON"
]

# 4. Create mappings from label to ID and ID to label
label2id = {l: i for i, l in enumerate(label_list)}
id2label = {i: l for l, i in label2id.items()}

# 5. Define the function to align our word-level labels with sub-word tokens
def tokenize_and_align_labels(examples):
    # Tokenize the pre-split words
    tokenized = tokenizer(examples["tokens"], truncation=True, is_split_into_words=True)
    labels = []
    
    # Loop through each sentence's tags in the batch
    for i, label in enumerate(examples["ner_tags"]):
        word_ids = tokenized.word_ids(batch_index=i)
        label_ids = []
        prev_word_id = None
        
        # Loop through each token in the tokenized sentence
        for word_id in word_ids:
            if word_id is None:
                # Special tokens like [CLS] and [SEP] get -100 so they are ignored during training
                label_ids.append(-100)
            elif word_id != prev_word_id:
                # The first sub-word token gets the actual label
                label_ids.append(label[word_id])
            else:
                # Subsequent sub-word tokens get -100
                label_ids.append(-100)
            prev_word_id = word_id
            
        labels.append(label_ids)
        
    tokenized["labels"] = labels
    return tokenized
