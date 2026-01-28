# test_slide_planner.py
"""
Test script for slide_planner.py using the new Academic Beamer planning system.
Uses OpenAI-compatible endpoint for Gemini API with rate limiting.
"""

import os
import sys
import time

# Add src to path
sys.path.insert(0, os.getcwd())

from dotenv import load_dotenv
load_dotenv()

from langchain_openai import ChatOpenAI
from src.graph.state import State
from src.nodes.slide_planner import planning_slide

# --- Mock LLM wrapper class (to match expected interface) ---
class LLMWrapper:
    def __init__(self, llm):
        self.llm = llm

# --- Setup LLM using OpenAI-compatible endpoint ---
def setup_llm():
    api_key = os.getenv('GEMINI_API_KEY')
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found in environment")
    
    print(f"Using API key: {api_key[:10]}...")
    
    # Using OpenAI-compatible endpoint for Gemini
    llm = ChatOpenAI(
        model="gemini-2.0-flash",
        api_key=api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        temperature=0.5,
        max_tokens=8000,
        max_retries=3,  # Add retry
    )
    return LLMWrapper(llm)

# --- Test Data (simulate chunk_organizer output) ---
def get_test_slide_chunks():
    return [
        {
            'position': 0,
            'heading': 'INTRO',
            'text_content': 'Title: Machine Learning Fundamentals\nSubtitle: An Introduction'
        },
        {
            'position': 1,
            'heading': 'What is Machine Learning?',
            'text_content': '''What is Machine Learning?

Machine learning is a subset of artificial intelligence (AI) that enables systems to learn and improve from experience without being explicitly programmed.

Key concepts:
- Supervised Learning
- Unsupervised Learning  
- Reinforcement Learning'''
        },
        {
            'position': 2,
            'heading': 'Linear Regression',
            'text_content': '''Linear Regression

Linear regression is a statistical method for modeling the relationship between a dependent variable and one or more independent variables.

The formula is: $y = mx + b$

Where:
- y is the predicted value
- m is the slope
- x is the input variable
- b is the y-intercept'''
        },
        {
            'position': -2,
            'heading': 'THANK_YOU',
            'text_content': 'Thank you for your attention!'
        }
    ]

def get_test_context_maps():
    return [
        "[Slide 1] INTRO SLIDE",
        "[Slide 2] What is Machine Learning?",
        "[Slide 3] Linear Regression",
        "[Slide 4] THANK YOU SLIDE"
    ]

# --- Main Test ---
def test_slide_planner():
    print("=" * 60)
    print("Testing Slide Planner")
    print("=" * 60)
    
    # Wait a bit before starting to avoid rate limits
    print("\n⏳ Waiting 5 seconds before starting (rate limit cooldown)...")
    time.sleep(5)
    
    # Setup
    llm = setup_llm()
    
    # Create state with test data
    state = State(
        slide_chunks=get_test_slide_chunks(),
        slide_context_maps=get_test_context_maps(),
        document_structure=[{"title": "ML Fundamentals", "level": 1, "children": []}]
    )
    
    # Create config
    config = {
        "configurable": {
            "llm": llm,
            "stream_callback": None
        }
    }
    
    print(f"\nInput: {len(state.slide_chunks)} slide chunks")
    for i, chunk in enumerate(state.slide_chunks):
        print(f"  Chunk {i+1}: {chunk.get('heading', 'N/A')}")
    
    # Run planner
    print("\n" + "-" * 60)
    result_state = planning_slide(state, config)
    
    # Check results
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    
    if result_state.slide_plans:
        print(f"\n✅ Generated {len(result_state.slide_plans)} slide plans:")
        for i, plan in enumerate(result_state.slide_plans):
            print(f"\n--- Plan {i+1} ---")
            print(f"  Title: {plan.get('title', 'N/A')}")
            print(f"  Layout: {plan.get('layout_type', 'N/A')}")
            reasoning = plan.get('reasoning', 'N/A')
            if reasoning and len(reasoning) > 100:
                reasoning = reasoning[:100] + "..."
            print(f"  Reasoning: {reasoning}")
    else:
        print("\n❌ No slide plans generated!")

if __name__ == "__main__":
    test_slide_planner()
