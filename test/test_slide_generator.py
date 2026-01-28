# test/test_slide_generator.py
"""
Test script for slide_generator.py.
Tests the LaTeX generation from slide plans and content chunks.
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
from src.nodes.slide_generator import generate_slide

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
        max_tokens=4000,
        max_retries=3,
    )
    return LLMWrapper(llm)

# --- Test Data (simulate slide_planner output) ---
def get_test_slide_plans():
    """Simulates the output from slide_planner."""
    return [
        {
            "slide_index": 1,
            "title": "Machine Learning Fundamentals",
            "layout_type": "title_slide",
            "breadcrumbs": "",
            "content_blocks": [],
            "has_existing_image": False,
            "has_visualization": False,
            "reasoning": "This is the intro slide with title and subtitle."
        },
        {
            "slide_index": 2,
            "title": "What is Machine Learning?",
            "layout_type": "two_columns",
            "breadcrumbs": "Introduction > Concepts",
            "content_blocks": [
                {"type": "text", "content": "Machine learning is a subset of AI."},
                {"type": "bullet", "content": "Supervised Learning"},
                {"type": "bullet", "content": "Unsupervised Learning"},
                {"type": "bullet", "content": "Reinforcement Learning"}
            ],
            "has_existing_image": False,
            "has_visualization": False,
            "reasoning": "Content heavy slide about ML concepts."
        },
        {
            "slide_index": 3,
            "title": "Linear Regression Formula",
            "layout_type": "standard_list",
            "breadcrumbs": "Models > Linear",
            "content_blocks": [
                {"type": "text", "content": "Linear regression models the relationship between variables."},
                {"type": "equation", "content": "y = mx + b"}
            ],
            "has_existing_image": False,
            "has_visualization": False,
            "latex_config": {"is_fragile": False},
            "reasoning": "Slide with mathematical formula."
        },
        {
            "slide_index": 4,
            "title": "Thank You",
            "layout_type": "section_header",
            "breadcrumbs": "",
            "content_blocks": [
                {"type": "text", "content": "Thank you for your attention!"}
            ],
            "has_existing_image": False,
            "has_visualization": False,
            "reasoning": "Closing slide."
        }
    ]

def get_test_slide_chunks():
    """Simulates the chunks from chunk_organizer."""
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


def test_single_slide_generation():
    """Test generating a single slide."""
    print("=" * 60)
    print("Testing Single Slide Generation")
    print("=" * 60)
    
    llm = setup_llm()
    
    # Create state - simulate that we're on slide index 1 (second slide)
    slide_chunks = get_test_slide_chunks()
    slide_plans = get_test_slide_plans()
    
    state = State(
        slide_chunks=slide_chunks[1:],  # Remaining chunks after first
        slide_plans=slide_plans,
        current_slide_index=1,  # We're processing slide index 1
        current_slide_text=slide_chunks[1],  # The chunk we're processing
        slide_content=[],  # No slides generated yet (for context)
        length_slide_chunks=len(slide_chunks)
    )
    
    config = {
        "configurable": {
            "llm": llm,
            "stream_callback": None
        }
    }
    
    print(f"\nInput:")
    print(f"  Current Index: {state.current_slide_index}")
    print(f"  Chunk Heading: {state.current_slide_text.get('heading', 'N/A')}")
    print(f"  Plan Layout: {slide_plans[1].get('layout_type', 'N/A')}")
    
    # Run generator
    print("\n" + "-" * 60)
    result_state = generate_slide(state, config)
    
    # Check results
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    
    if result_state.slide_content:
        print(f"\n[OK] Generated {len(result_state.slide_content)} slide(s)")
        for slide in result_state.slide_content:
            print(f"\n--- Slide {slide.get('index', '?') + 1}: {slide.get('heading', 'N/A')} ---")
            latex = slide.get('latex', '')
            # Show first 500 chars of LaTeX
            if len(latex) > 500:
                print(latex[:500] + "\n... (truncated)")
            else:
                print(latex)
    else:
        print("\n[FAIL] No slides generated!")


def test_multiple_slides_with_context():
    """Test generating multiple slides to verify context passing."""
    print("\n" + "=" * 60)
    print("Testing Multiple Slides with Context")
    print("=" * 60)
    
    llm = setup_llm()
    slide_chunks = get_test_slide_chunks()
    slide_plans = get_test_slide_plans()
    
    # Create initial state
    state = State(
        slide_chunks=slide_chunks.copy(),
        slide_plans=slide_plans,
        current_slide_index=-1,  # Will be incremented
        current_slide_text=None,
        slide_content=[],
        length_slide_chunks=len(slide_chunks)
    )
    
    config = {
        "configurable": {
            "llm": llm,
            "stream_callback": None
        }
    }
    
    # Simulate the loop: process first 2 slides
    for i in range(2):
        print(f"\n{'='*40}")
        print(f"Processing Slide {i + 1}")
        print(f"{'='*40}")
        
        # Simulate provide_next_slide
        if state.slide_chunks:
            next_chunk = state.slide_chunks.pop(0)
            state.current_slide_text = next_chunk
            state.current_slide_index = i
        
        # Generate
        state = generate_slide(state, config)
        
        # Wait between slides to avoid rate limiting
        if i < 1:
            print("\n[WAIT] Waiting 3 seconds (rate limit)...")
            time.sleep(3)
    
    # Final results
    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    print(f"\n[OK] Generated {len(state.slide_content)} slides total")
    
    for slide in state.slide_content:
        print(f"\n--- Slide {slide.get('index', '?') + 1}: {slide.get('heading', 'N/A')} ---")
        latex_preview = slide.get('latex', '')[:200]
        print(f"{latex_preview}...")


if __name__ == "__main__":
    print("Select test:")
    print("1. Single slide generation")
    print("2. Multiple slides with context")
    print("3. Both tests")
    
    choice = input("\nEnter choice (1/2/3): ").strip()
    
    if choice == "1":
        test_single_slide_generation()
    elif choice == "2":
        test_multiple_slides_with_context()
    else:
        test_single_slide_generation()
        print("\n" + "#" * 60 + "\n")
        time.sleep(5)  # Wait between tests
        test_multiple_slides_with_context()
