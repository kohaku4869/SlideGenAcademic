# check_quota.py
import os
from dotenv import load_dotenv
load_dotenv(override=True)
import requests

key = os.getenv('GEMINI_API_KEY')
print(f"API Key: {key[:15]}...{key[-5:]}")

# List models to confirm key works
url = f'https://generativelanguage.googleapis.com/v1beta/models?key={key}'
resp = requests.get(url)
print(f"\nList Models Status: {resp.status_code}")

if resp.status_code == 200:
    models = resp.json().get('models', [])
    print(f"Found {len(models)} models - API Key is valid!")
    
    # Show some flash models
    flash_models = [m['name'] for m in models if 'flash' in m['name'].lower()]
    print(f"\nFlash models available: {flash_models[:5]}")
else:
    print(f"Error: {resp.text}")
