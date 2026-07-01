import json
import random
import os

# Entity IDs mapped to labels (from ner_data_prep.py)
# 0: O
# 1: B-MIL-UNIT, 2: I-MIL-UNIT 
# 3: B-WEAPON, 4: I-WEAPON
# 5: B-LOCATION, 6: I-LOCATION
# 7: B-PERSON, 8: I-PERSON

units = ["3rd Armored Division", "101st Airborne", "5th Fleet", "Special Forces Group", "Naval Strike Wing", "1st Infantry Battalion", "75th Ranger Regiment"]
weapons = ["T-90 tank", "Javelin ATGM", "Su-35 fighter", "Kalibr missile", "F-16 Falcon", "HIMARS", "Patriot battery", "Leopard 2 tank"]
locations = ["Kherson", "Black Sea", "Zaporizhzhia Oblast", "Ramstein AFB", "Kyiv", "Donetsk", "Crimea", "Odessa"]
persons = ["General Valery Zaluzhny", "Col. Smith", "Captain Price", "Admiral Bauer", "Lieutenant Davis", "Commander Shepard"]

templates = [
    "The {unit} deployed {weapon} in {location} under the command of {person} .",
    "{person} ordered the {unit} to move to {location} .",
    "{weapon} strikes were reported near {location} .",
    "Forces from {unit} successfully intercepted a {weapon} over {location} .",
    "During the briefing , {person} highlighted the importance of {location} for the {unit} .",
    "A massive deployment of {weapon} was spotted in {location} .",
    "The {unit} and their {weapon} arrived at {location} to assist {person} .",
    "Intelligence indicates {person} is leading the {unit} toward {location} with heavy {weapon} support ."
]

def tokenize_and_tag(template, unit, weapon, location, person):
    tokens = []
    tags = []
    
    words = template.split(" ")
    for word in words:
        if word == "{unit}":
            parts = unit.split(" ")
            tokens.append(parts[0])
            tags.append(1) # B-MIL-UNIT
            for part in parts[1:]:
                tokens.append(part)
                tags.append(2) # I-MIL-UNIT
        elif word == "{weapon}":
            parts = weapon.split(" ")
            tokens.append(parts[0])
            tags.append(3) # B-WEAPON
            for part in parts[1:]:
                tokens.append(part)
                tags.append(4) # I-WEAPON
        elif word == "{location}":
            parts = location.split(" ")
            tokens.append(parts[0])
            tags.append(5) # B-LOCATION
            for part in parts[1:]:
                tokens.append(part)
                tags.append(6) # I-LOCATION
        elif word == "{person}":
            parts = person.split(" ")
            tokens.append(parts[0])
            tags.append(7) # B-PERSON
            for part in parts[1:]:
                tokens.append(part)
                tags.append(8) # I-PERSON
        else:
            tokens.append(word)
            tags.append(0) # O
            
    return tokens, tags

def generate_dataset(num_samples, filename):
    os.makedirs('data', exist_ok=True)
    filepath = os.path.join('data', filename)
    with open(filepath, 'w', encoding='utf-8') as f:
        for _ in range(num_samples):
            template = random.choice(templates)
            unit = random.choice(units)
            weapon = random.choice(weapons)
            location = random.choice(locations)
            person = random.choice(persons)
            
            tokens, tags = tokenize_and_tag(template, unit, weapon, location, person)
            
            json_record = {
                "tokens": tokens,
                "ner_tags": tags
            }
            f.write(json.dumps(json_record) + '\n')
            
    print(f"Generated {num_samples} records in {filepath}")

if __name__ == "__main__":
    generate_dataset(3000, "train.jsonl")
    generate_dataset(500, "validation.jsonl")
