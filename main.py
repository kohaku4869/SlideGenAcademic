# main.py
"""
Main entry point for running the slide generation workflow.
Usage: uv run python main.py <document_path>
"""

import os
import sys
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from src.graph.builder import compile_workflow
from src.graph.state import State

# Load environment variables
load_dotenv()


def setup_llm():
    """Initialize the LLM with Gemini API."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found in environment variables")
    
    llm = ChatOpenAI(
        model="gemini-2.0-flash",
        api_key=api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        temperature=0.3,
    )
    return llm


def run_workflow(document_path: str):
    """
    Run the slide generation workflow on a document.
    
    Args:
        document_path: Path to the document (markdown, docx, etc.)
    """
    print("=" * 60)
    print("SLIDE GENERATION WORKFLOW")
    print("=" * 60)
    print(f"Document: {document_path}")
    print()
    
    # Check file exists
    if not os.path.exists(document_path):
        print(f"[ERROR] File not found: {document_path}")
        return None
    
    # Read document content
    print("[1/3] Reading document...")
    with open(document_path, "r", encoding="utf-8") as f:
        document_content = f.read()
    print(f"[OK] Read {len(document_content)} characters")
    
    # Extract title from first heading or filename
    import re
    title_match = re.search(r'^#\s+(.+)$', document_content, re.MULTILINE)
    if title_match:
        document_title = title_match.group(1).strip()
    else:
        document_title = os.path.splitext(os.path.basename(document_path))[0]
    print(f"[OK] Document title: {document_title}")
    
    # Setup LLM
    print("[2/3] Setting up LLM...")
    llm = setup_llm()
    print(f"[OK] Using model: {llm.model_name}")
    
    # Compile workflow
    print("[3/3] Compiling workflow...")
    workflow = compile_workflow()
    print("[OK] Workflow compiled")
    print()
    
    # Prepare initial state with document content
    initial_state = State(
        document_title=document_title,
        plain_text=document_content,  # This is the key fix!
        document_structure=[],
        slide_chunks=[],
        slide_plans=[],
        slide_content=[],
    )
    
    # Prepare config with LLM
    config = {
        "configurable": {
            "llm": llm,
            "document_path": document_path,
        }
    }
    
    # Run workflow
    print("=" * 60)
    print("STARTING WORKFLOW EXECUTION")
    print("=" * 60)
    
    try:
        result = workflow.invoke(initial_state, config)
        
        print()
        print("=" * 60)
        print("WORKFLOW COMPLETED")
        print("=" * 60)
        
        # Print summary
        print(f"Generated slides: {len(result.slide_content)}")
        print(f"Slide plans: {len(result.slide_plans)}")
        
        # Save generated slides to file
        if result.slide_content:
            output_dir = "build"
            os.makedirs(output_dir, exist_ok=True)
            
            # Append slides to main.tex
            slides_latex = "\n\n".join([
                slide.get("latex", "") for slide in result.slide_content
            ])
            
            # Read existing preamble
            main_tex_path = os.path.join(output_dir, "main.tex")
            if os.path.exists(main_tex_path):
                with open(main_tex_path, "r", encoding="utf-8") as f:
                    preamble = f.read()
                
                # Append slides and end document
                full_latex = preamble + "\n" + slides_latex + "\n\n\\end{document}\n"
                
                with open(main_tex_path, "w", encoding="utf-8") as f:
                    f.write(full_latex)
                
                print(f"[OK] Saved to {main_tex_path}")
            else:
                # No preamble, create basic document
                with open(main_tex_path, "w", encoding="utf-8") as f:
                    f.write(slides_latex)
                print(f"[WARN] No preamble found, saved raw slides to {main_tex_path}")
        
        return result
        
    except Exception as e:
        print(f"[ERROR] Workflow failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    """Main entry point."""
    if len(sys.argv) < 2:
        # Default to linear_regression.md
        document_path = "linear_regression.md"
        print(f"[INFO] No document specified, using default: {document_path}")
    else:
        document_path = sys.argv[1]
    
    run_workflow(document_path)


if __name__ == "__main__":
    main()
