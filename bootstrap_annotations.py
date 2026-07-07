import os
import json
import re
import random

# Keyword lists for heuristic matching
MIL_UNITS = ["101st Airborne Division", "101st Airborne", "Airborne Division", "Special Air Service", "Armed Forces of Ukraine", "Russian Armed Forces", "Army", "Brigade", "Regiment", "Battalion", "Air Force", "Navy", "Marines", "Fleet", "Ministry of Defense"]
WEAPONS = ["M142 HIMARS", "HIMARS", "F-16 Fighting Falcon", "F-16", "Leopard 2", "Leopard", "tank", "missile", "artillery", "drone", "UAV", "aircraft", "fighter", "helicopter", "rifle", "ammunition", "weapons"]
LOCATIONS = ["Kyiv", "Ukraine", "Russia", "Kherson", "Zaporizhzhia", "Donetsk", "Crimea", "Odesa", "Odessa", "Moscow", "Europe", "Ramstein", "Black Sea", "USA", "United States", "UK", "Britain", "London", "Washington"]
PERSONS = ["Valerii Zaluzhnyi", "Zaluzhnyi", "Vladimir Putin", "Putin", "Volodymyr Zelenskyy", "Zelenskyy", "Zelensky", "Oleksandr Syrskyi", "Syrskyi", "Joe Biden", "Biden", "General", "Commander", "President"]

def match_entity(word, next_word=None):
    w = word.strip('.,!?;:()[]"\'')
    if not w:
        return None, False
    
    # Check bigrams if possible
    if next_word:
        nw = next_word.strip('.,!?;:()[]"\'')
        bigram = f"{w} {nw}"
        if any(unit.lower() == bigram.lower() for unit in MIL_UNITS):
            return "MIL-UNIT", True
        if any(weapon.lower() == bigram.lower() for weapon in WEAPONS):
            return "WEAPON", True
        if any(loc.lower() == bigram.lower() for loc in LOCATIONS):
            return "LOCATION", True
        if any(person.lower() == bigram.lower() for person in PERSONS):
            return "PERSON", True
            
    # Check unigrams
    if any(unit.lower() == w.lower() for unit in MIL_UNITS):
        return "MIL-UNIT", False
    if any(weapon.lower() == w.lower() for weapon in WEAPONS):
        return "WEAPON", False
    if any(loc.lower() == w.lower() for loc in LOCATIONS):
        return "LOCATION", False
    if any(person.lower() == w.lower() for person in PERSONS):
        return "PERSON", False
        
    return None, False

def process_file(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        text = f.read()
        
    # Split into sentences roughly
    sentences = re.split(r'(?<=[.!?])\s+', text)
    
    dataset = []
    
    for sentence in sentences:
        words = sentence.split()
        if not words or len(words) < 5:
            continue
            
        tokens = []
        tags = []
        
        skip_next = False
        for i in range(len(words)):
            if skip_next:
                skip_next = False
                continue
                
            w = words[i]
            next_w = words[i+1] if i + 1 < len(words) else None
            
            clean_w = w.strip('.,!?;:()[]"\'')
            if not clean_w:
                tokens.append(w)
                tags.append(0)
                continue
                
            ent_type, matched_bigram = match_entity(w, next_w)
            
            if ent_type:
                # Map to ID
                if ent_type == "MIL-UNIT":
                    b_id, i_id = 1, 2
                elif ent_type == "WEAPON":
                    b_id, i_id = 3, 4
                elif ent_type == "LOCATION":
                    b_id, i_id = 5, 6
                else: # PERSON
                    b_id, i_id = 7, 8
                    
                if matched_bigram:
                    tokens.append(w)
                    tags.append(b_id)
                    tokens.append(next_w)
                    tags.append(i_id)
                    skip_next = True
                else:
                    tokens.append(w)
                    tags.append(b_id)
            else:
                tokens.append(w)
                tags.append(0)
                
        dataset.append({
            "tokens": tokens,
            "ner_tags": tags
        })
        
    return dataset

def main():
    data_dir = "data"
    all_data = []
    
    for filename in os.listdir(data_dir):
        if filename.endswith(".txt"):
            filepath = os.path.join(data_dir, filename)
            all_data.extend(process_file(filepath))
            
    # filter out sentences with no entities to keep density high
    filtered_data = [d for d in all_data if any(tag != 0 for tag in d['ner_tags'])]
    
    print(f"Generated {len(filtered_data)} sentences with entities from real text.")
    
    # We might not get 3000 sentences from just a few wiki pages, 
    # but it will be much higher quality than the templates.
    # To artificially boost size, we can mix in the synthetic ones or duplicate with augmentation, 
    # but let's stick to real text for now.
    
    # Shuffle and split
    random.seed(42)
    random.shuffle(filtered_data)
    
    split_idx = int(len(filtered_data) * 0.8)
    train_data = filtered_data[:split_idx]
    val_data = filtered_data[split_idx:]
    
    with open(os.path.join(data_dir, "train.jsonl"), 'w', encoding='utf-8') as f:
        for d in train_data:
            f.write(json.dumps(d) + '\n')
            
    with open(os.path.join(data_dir, "validation.jsonl"), 'w', encoding='utf-8') as f:
        for d in val_data:
            f.write(json.dumps(d) + '\n')
            
    print(f"Saved {len(train_data)} training and {len(val_data)} validation samples.")

if __name__ == "__main__":
    main()
