# src/graph/builder.py
"""
LangGraph workflow builder for slide generation pipeline.

Workflow:
1. convert_document: Read and parse document
2. auto_structure (conditional): Generate structure if missing
3. split_content: Split into slide-sized chunks
4. organize_chunks: Organize and add special slides
5. preamble_generator: Create LaTeX preamble
6. planning_slide: Create design plans for each slide
7. Loop: provide_next_slide -> generate_slide -> evaluator -> (retry or next)
8. End when all slides are generated
"""

from src.nodes.document_reader import convert_document
from src.nodes.auto_structure_generator import generate_structure_from_plaintext
from src.nodes.content_splitter import split_content
from src.nodes.chunk_organizer import organize_chunks
from src.nodes.slide_planner import planning_slide
from src.nodes.next_slide_provider import provide_next_slide
from src.nodes.slide_generator import generate_slide
from src.nodes.preamble_generator import preamble_generator
from src.nodes.slide_evaluator import slide_evaluator
from src.graph.state import State
from langgraph.graph import StateGraph, END


def route_to_task(state: State) -> str:
    """
    Router: Check if there are remaining slides to process.
    Returns 'generate_slide' if queue has items, END otherwise.
    """
    print("--- Router: route_to_task ---")
    
    # Access Pydantic model attribute directly
    slide_chunks = state.slide_chunks
    
    if slide_chunks and len(slide_chunks) > 0:
        print(f"[INFO] {len(slide_chunks)} slides remaining in queue. Continue generation.")
        return "generate_slide"
    else:
        print("[INFO] No slides remaining. Ending workflow.")
        return END


def route_after_convert(state: State) -> str:
    """
    Router: Determines whether to use auto-structure generation or proceed normally.
    Routes based on presence of document structure.
    """
    print("--- Router: route_after_convert ---")
    
    # Access Pydantic model attributes directly
    doc_structure = state.document_structure
    plain_text = state.plain_text
    
    print(f"[DEBUG] Router state:")
    print(f"   - document_structure length: {len(doc_structure) if doc_structure else 0}")
    print(f"   - plain_text exists: {plain_text is not None}")
    if plain_text:
        print(f"   - plain_text length: {len(plain_text)} chars")
    
    if doc_structure and len(doc_structure) > 0:
        print("[OK] Document has hierarchical structure. Proceeding to split_content.")
        return "split_content"
    else:
        print("[INFO] Document has no structure. Routing to auto_structure generation.")
        return "auto_structure"


def route_after_evaluation(state: State) -> str:
    """
    Router: Decides whether to accept slide or regenerate based on evaluation.
    """
    print("--- Router: route_after_evaluation ---")
    
    decision = state.eval_decision
    retry_count = state.retry_count
    max_retries = state.max_retries
    
    print(f"[DEBUG] Evaluation decision: {decision}, retries: {retry_count}/{max_retries}")
    
    if decision == "accept":
        print("[OK] Slide accepted. Moving to next slide.")
        return "provide_next_slide"
    else:
        if retry_count >= max_retries:
            print(f"[WARN] Max retries ({max_retries}) reached. Accepting slide anyway.")
            return "provide_next_slide"
        else:
            print(f"[INFO] Slide rejected. Regenerating (attempt {retry_count + 1})...")
            return "generate_slide"


def build_workflow(use_evaluator: bool = True) -> StateGraph:
    """
    Build the slide generation workflow graph.
    
    Args:
        use_evaluator: If True, includes LaTeX evaluation loop for quality control.
                      If False, uses simple generation flow without validation.
    
    Returns:
        StateGraph workflow (not compiled).
    """
    # Create the graph
    workflow = StateGraph(State)
    
    # --- Add all nodes ---
    workflow.add_node("convert_document", convert_document)
    workflow.add_node("auto_structure", generate_structure_from_plaintext)
    workflow.add_node("split_content", split_content)
    workflow.add_node("organize_chunks", organize_chunks)
    workflow.add_node("preamble_generator", preamble_generator)
    workflow.add_node("planning_slide", planning_slide)
    workflow.add_node("provide_next_slide", provide_next_slide)
    workflow.add_node("generate_slide", generate_slide)
    
    if use_evaluator:
        workflow.add_node("evaluator", slide_evaluator)
    
    # --- Set entry point ---
    workflow.set_entry_point("convert_document")
    
    # --- Add edges ---
    
    # After document conversion, check if structure exists
    workflow.add_conditional_edges(
        "convert_document",
        route_after_convert,
        {
            "split_content": "split_content",
            "auto_structure": "auto_structure"
        }
    )
    
    # Auto-structure leads to split_content
    workflow.add_edge("auto_structure", "split_content")
    
    # Content pipeline: split -> organize -> preamble -> plan -> loop
    workflow.add_edge("split_content", "organize_chunks")
    workflow.add_edge("organize_chunks", "preamble_generator")
    workflow.add_edge("preamble_generator", "planning_slide")
    workflow.add_edge("planning_slide", "provide_next_slide")
    
    # Slide generation loop
    workflow.add_conditional_edges(
        "provide_next_slide",
        route_to_task,
        {
            "generate_slide": "generate_slide",
            END: END
        }
    )
    
    if use_evaluator:
        # With evaluator: generate -> evaluate -> (accept: next, deny: regenerate)
        workflow.add_edge("generate_slide", "evaluator")
        workflow.add_conditional_edges(
            "evaluator",
            route_after_evaluation,
            {
                "provide_next_slide": "provide_next_slide",
                "generate_slide": "generate_slide"
            }
        )
    else:
        # Without evaluator: generate -> next directly
        workflow.add_edge("generate_slide", "provide_next_slide")
    
    return workflow


def compile_workflow(use_evaluator: bool = True):
    """
    Build and compile the workflow for execution.
    
    Args:
        use_evaluator: If True, includes LaTeX validation (default).
    
    Returns:
        Compiled workflow ready for .invoke() or .stream()
    """
    workflow = build_workflow(use_evaluator)
    return workflow.compile()