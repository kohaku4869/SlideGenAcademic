# src/nodes/document_converter.py

import re
import json
from typing import Dict, Any, List, Tuple, Optional
from src.graph.state import State
from langchain_core.runnables import RunnableConfig
import time

def parse_markdown_to_hierarchical_json(markdown_text: str) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Parses a Markdown string into a hierarchical JSON structure.
    **IMPROVEMENT**: This version now strips pre-existing numbering from titles.
    """
    lines = markdown_text.strip().split('\n')
    root_nodes, ancestry_stack, preamble_lines = [], [], []
    first_heading_found = False

    for line in lines:
        line = line.strip()
        if not line:
            continue
        heading_match = re.match(r'^(#+)\s+(.*)', line)

        if heading_match:
            first_heading_found = True
            level = len(heading_match.group(1))
            raw_title = heading_match.group(2).strip().replace('**', '')

            # --- KEY IMPROVEMENT: Strip leading numbers like "1.", "3.1", etc. ---
            clean_title = re.sub(r'^\s*(\d+(\.\d+)*)\.?\s*', '', raw_title).strip()

            new_node = {"level": level, "title": clean_title, "content": [], "children": []}

            while ancestry_stack and ancestry_stack[-1]['level'] >= level:
                ancestry_stack.pop()
            if not ancestry_stack:
                root_nodes.append(new_node)
            else:
                ancestry_stack[-1]['children'].append(new_node)
            ancestry_stack.append(new_node)
        else:
            if not first_heading_found:
                preamble_lines.append(line.replace('**', ''))
            elif ancestry_stack:
                ancestry_stack[-1]['content'].append(line)

    def _join_content_recursively(node):
        node['content'] = "\n".join(node.get('content', [])).strip()
        for child in node.get('children', []):
            _join_content_recursively(child)

    for root_node in root_nodes:
        _join_content_recursively(root_node)

    preamble_content = "\n".join(preamble_lines).strip()
    return preamble_content, root_nodes

def convert_document(state: State, config: Optional[RunnableConfig] = None) -> State:
    """
    Node 1: Reads DOCX, converts to Markdown, parses it into a clean hierarchical
    JSON structure, and initializes the state.
    SKIP if slide_chunks already exists (from idea generation)
    """
    print("\n---------------- Executing Node: convert_document ----------------")
    
    # Skip if slide_chunks already provided (idea-based workflow)
    if state.slide_chunks:
        print("[SKIP] convert_document: slide_chunks already exists")
        return state
    
    start_time = time.time()
    
    # Emit streaming event
    if config:
        configurable = config.get('configurable', {})
        stream_callback = configurable.get('stream_callback')
        if stream_callback:
            stream_callback('status', {
                'step': 1,
                'title': 'Phân tích nội dung',
                'description': 'Đang đọc và phân tích cấu trúc tài liệu...',
                'message': 'Đang xử lý nội dung...'
            })

    # Get markdown text directly from state
    markdown_text = state.plain_text
    
    if not markdown_text:
        error_msg = "[ERROR] No markdown text found in state['plain_text']!"
        print(f"\n{error_msg}")
        raise ValueError(error_msg)

    print(f"[INFO] Markdown text length: {len(markdown_text)} characters")

    title, structure = parse_markdown_to_hierarchical_json(markdown_text)
    print(f"Parsed Markdown. Found title '{title}' and {len(structure)} root items.")
    
    # Check if document has hierarchical structure
    has_structure = len(structure) > 0
    
    print(f"[DEBUG] has_structure = {has_structure}, structure length = {len(structure)}")
    
    # Get workflow mode from state
    workflow_mode = state.workflow_mode
    print(f"[DEBUG] workflow_mode = {workflow_mode}")
    
    # VALIDATION: If user chose 'auto' (Doc With Heading) but document has no structure, raise error
    if workflow_mode == 'auto' and not has_structure:
        error_msg = (
            "[ERROR] Document has no heading structure!\n\n"
            "You selected 'Auto With Doc Heading' mode but the document has no heading (H1, H2, H3...).\n\n"
            "Please:\n"
            "1. Add headings to the document, or\n"
            "2. Choose 'Auto' mode so AI can generate structure"
        )
        print(f"\n{'='*60}")
        print(error_msg)
        print(f"{'='*60}\n")
        raise ValueError(error_msg)
    
    if has_structure:
        # Document has headings - use normal flow
        print(f"[OK] Document has {len(structure)} sections with headings")
        state.document_title = title
        state.document_structure = structure
        print("Document Structure (first level):")
        print(json.dumps(structure, indent=2, ensure_ascii=False))
    else:
        # No structure detected - will use auto-structure generation
        print("[WARN] No hierarchical structure detected (no headings found)")
        print("[INFO] Will use AI to generate structure from plain text")
        
        # Use title provided or default
        if not title or title.strip() == '':
            title = "Untitled Presentation"
        
        state.document_title = title
        state.document_structure = []  # Empty - will be generated by auto_structure node
        
        print(f"[INFO] Plain text stored: {len(markdown_text)} characters")
        print(f"[INFO] Document title: {title}")
    
    end_time = time.time()
    print(f"Document processing took {end_time - start_time:.2f} seconds.")

    return state