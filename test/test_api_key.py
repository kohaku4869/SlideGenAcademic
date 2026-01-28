# test_api_key.py
"""Quick test to check if Gemini API key works and list available models."""

import os
from dotenv import load_dotenv
load_dotenv()

import google.generativeai as genai

api_key = os.getenv('GEMINI_API_KEY')
print(f"API Key (first 10 chars): {api_key[:10]}...")

genai.configure(api_key=api_key)

print("\n=== Available Models ===")
for m in genai.list_models():
    if 'generateContent' in m.supported_generation_methods:
        print(f"  - {m.name}")

print("\n=== Quick Test ===")
try:
    model = genai.GenerativeModel('gemini-2.0-flash-lite')
    response = model.generate_content("Say hello in Vietnamese")
    print(f"Response: {response.text}")
    print("✅ API Key works!")
except Exception as e:
    print(f"❌ Error: {e}")
