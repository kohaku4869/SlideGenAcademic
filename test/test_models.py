# test_models.py
import os
from dotenv import load_dotenv
load_dotenv(override=True)
import requests

key = os.getenv('GEMINI_API_KEY')
print(f"API Key: {key[:15]}...")

# Try different models
models = ['gemini-1.5-flash-8b', 'gemini-2.0-flash-lite', 'gemini-2.0-flash-thinking-exp']

for model in models:
    print(f'\nTesting {model}...')
    url = f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}'
    data = {'contents': [{'parts': [{'text': 'Hi'}]}]}
    resp = requests.post(url, json=data)
    print(f'  Status: {resp.status_code}')
    if resp.status_code == 200:
        print('  SUCCESS!')
        print(f'  Response: {resp.text[:200]}')
        break
    else:
        error = resp.json().get('error', {})
        msg = error.get('message', '')[:100]
        print(f'  Error: {msg}')
