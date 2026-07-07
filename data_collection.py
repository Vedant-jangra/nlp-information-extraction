import requests
import os

def fetch_military_text(topic, filename):
    # The 'wikipedia' Python package has a known bug causing JSONDecodeErrors.
    # We instead directly query the Wikipedia REST API using the 'requests' library.
    url = f"https://en.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1&titles={topic}&format=json"
    
    # Wikipedia API requires a valid User-Agent header
    headers = {'User-Agent': 'NLP_Project_Demo/1.0 (student@example.com)'}
    
    # Fetch the data and parse the JSON response
    response = requests.get(url, headers=headers).json()
    
    # Extract the plain text from the nested JSON response
    pages = response.get('query', {}).get('pages', {})
    content = list(pages.values())[0].get('extract', '')
    
    if not content:
        print(f"Failed to find text for '{topic}'")
        return

    # Ensure a 'data' directory exists
    os.makedirs('data', exist_ok=True)
    
    # Create the full file path
    filepath = os.path.join('data', filename)
    
    # Open the file in write mode with UTF-8 encoding and save the content
    with open(filepath, 'w', encoding='utf-8') as file:
        file.write(content)
        
    print(f"Successfully saved text for '{topic}' to {filepath}")

if __name__ == "__main__":
    topics = [
        ("Battle of Kyiv (2022)", "battle_of_kyiv.txt"),
        ("M142 HIMARS", "himars.txt"),
        ("Russian invasion of Ukraine", "ukraine_invasion.txt"),
        ("F-16 Fighting Falcon", "f16.txt"),
        ("Leopard 2", "leopard2.txt"),
        ("101st Airborne Division", "101st_airborne.txt"),
        ("Special Air Service", "sas.txt"),
        ("Valerii Zaluzhnyi", "zaluzhnyi.txt")
    ]
    
    for topic, filename in topics:
        fetch_military_text(topic, filename)
