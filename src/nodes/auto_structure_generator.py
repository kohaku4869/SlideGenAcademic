"""
Auto-Structure Generator Node
Generates hierarchical structure from plain text documents without headings
"""
import json
from typing import Dict, Any, List
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from src.graph.state import State
from langchain_core.runnables import RunnableConfig
import time

# System prompt for generating structure from plain text
AUTO_STRUCTURE_SYSTEM_PROMPT = """
You are an expert document analyst. Your task is to analyze plain text content and create a logical hierarchical structure.

INSTRUCTIONS:

1. **Analyze the Text**: Read the entire document carefully to understand its main themes and topics.
2. **Identify Structure**: Determine logical sections, main topics, and subtopics even if no headings exist.
3. **Create Hierarchy**: Build a nested structure with appropriate levels (Level 1, 2, 3, etc.).
4. **Generate Headings**: Create clear, concise headings for each section you identify.
5. **Distribute Content**: Assign content to appropriate sections.

## CRITICAL RULES:

- **SUMMARIZE CONCISELY**: Do not copy full text verbatim. Summarize the main points efficiently to reduce word count while keeping the core message.
- **PRESERVE KEY PHRASES**: You MUST retain specific terminology, technical terms, key marketing phrases, and important names/data from the original text.
- **LOGICAL GROUPING**: Group related concepts together.
- **CLEAR HEADINGS**: Create descriptive headings that reflect the content.

## OUTPUT FORMAT:

Return a JSON array of objects with this structure:

```json
[
  {{
    "level": 1,
    "title": "Main Section Title",
    "content": "Introduction or overview text for this section",
    "children": [
      {{
        "level": 2,
        "title": "Subsection Title",
        "content": "Detailed content for this subsection",
        "children": []
      }}
    ]
  }}
]
```

## GUIDELINES:

- Level 1: Main topics/chapters (3-7 sections typically)
- Level 2: Subtopics within each main section
- Level 3+: Further breakdowns if needed
- Content: Concise summary of the section, retaining key terminology
- Children: Array of nested sections (can be empty)

Return ONLY the JSON array, no additional text or markdown.
"""

HUMAN_PROMPT_TEMPLATE = """
---
DOCUMENT TO ANALYZE:

**Title:** {document_title}

**Full Text:**
{full_text}

---

Please analyze this document and create a hierarchical structure with appropriate headings and content distribution.
"""


def generate_structure_from_plaintext(state: State, config: RunnableConfig) -> State:
    """
    Generate hierarchical document structure from plain text using LLM
    
    This node is used when the document has no existing heading structure.
    It calls LLM to analyze the content and create logical sections.
    
    Args:
        state: Current workflow state containing plain_text
        config: Runtime configuration with LLM instance
        
    Returns:
        Updated state with document_structure populated
    """
    print("\n---------------- Executing Node: generate_structure_from_plaintext ----------------")
    
    # DEBUG: Print full state keys to see what's available
    print(f"[DEBUG] DEBUG auto_structure - State keys: {list(state.model_dump().keys())}")
    # Note: Pydantic fields always exist, checking content
    print(f"   - document_structure exists: {bool(state.document_structure)}")
    print(f"   - plain_text exists: {bool(state.plain_text)}")
    print(f"   - docx_file exists: {bool(state.docx_file)}")
    
    if state.document_structure:
        print(f"   - document_structure length: {len(state.document_structure)}")
    if state.plain_text:
        print(f"   - plain_text length: {len(state.plain_text)} chars")
    
    # Skip if document_structure already exists
    if state.document_structure:
        print("[SKIP]  Skipping auto-structure: document_structure already exists")
        return state
    
    start_time = time.time()
    
    # Get resources from config
    configurable = config["configurable"]
    llm = configurable.get('llm')
    
    # Emit streaming event
    stream_callback = configurable.get('stream_callback')
    if stream_callback:
        stream_callback('status', {
            'step': 1,
            'title': 'Phân tích cấu trúc',
            'description': 'Đang sử dụng AI để tạo cấu trúc tài liệu...',
            'message': 'AI đang phân tích và tổ chức nội dung'
        })
    
    if not llm:
        raise ValueError("LLM is not found in config. Cannot generate structure.")
    
    # Get data from state
    # Get data from state
    document_title = state.document_title or 'Untitled Document'
    plain_text = state.plain_text
    
    if not plain_text:
        raise ValueError("No plain_text found in state. Cannot generate structure.")
    
    print(f"[DOC] Generating structure for: {document_title}")
    print(f"[DATA] Text length: {len(plain_text)} characters")
    
    # Create prompt
    prompt = ChatPromptTemplate.from_messages([
        ("system", AUTO_STRUCTURE_SYSTEM_PROMPT),
        ("human", HUMAN_PROMPT_TEMPLATE)
    ])
    
    # Create chain
    chain = prompt | llm.llm | StrOutputParser()
    
    # Invoke LLM
    print("[AI] Calling LLM to generate structure...")
    llm_response_str = chain.invoke({
        "document_title": document_title,
        "full_text": plain_text
    })
    
    try:
        # Parse JSON response
        start_index = llm_response_str.find('[')
        if start_index == -1:
            start_index = llm_response_str.find('{')
        
        end_index = llm_response_str.rfind(']')
        if end_index == -1:
            end_index = llm_response_str.rfind('}')
        
        if start_index == -1 or end_index == -1:
            raise ValueError("Could not find JSON in LLM response")
        
        json_substring = llm_response_str[start_index:end_index + 1]
        document_structure = json.loads(json_substring, strict=False)
        
        # Ensure it's a list
        if isinstance(document_structure, dict):
            document_structure = [document_structure]
        
        if not isinstance(document_structure, list):
            raise ValueError("LLM response is not a valid JSON array")
        
        # Validate structure
        def validate_node(node: Dict, expected_level: int = 1) -> bool:
            """Validate node has required fields and correct structure"""
            if not isinstance(node, dict):
                return False
            
            if 'level' not in node or 'title' not in node:
                return False
            
            # Set content to empty string if not present
            if 'content' not in node:
                node['content'] = ''
            
            # Ensure children is a list
            if 'children' not in node:
                node['children'] = []
            elif not isinstance(node['children'], list):
                node['children'] = []
            
            # Recursively validate children
            for child in node['children']:
                if not validate_node(child, node['level'] + 1):
                    return False
            
            return True
        
        # Validate all root nodes
        valid_nodes = []
        for node in document_structure:
            if validate_node(node):
                valid_nodes.append(node)
            else:
                print(f"[WARN]  Skipping invalid node: {node.get('title', 'Unknown')}")
        
        if not valid_nodes:
            raise ValueError("No valid nodes generated by LLM")
        
        document_structure = valid_nodes
        
        print(f"[OK] Successfully generated structure with {len(document_structure)} top-level sections")
        
        # Count total nodes
        def count_nodes(nodes: List[Dict]) -> int:
            count = len(nodes)
            for node in nodes:
                count += count_nodes(node.get('children', []))
            return count
        
        total_nodes = count_nodes(document_structure)
        print(f"[DATA] Total sections created: {total_nodes}")
        
        # Update state
        # Update state
        state.document_structure = document_structure
        
        # Log structure summary
        print("\n📋 Generated Structure:")
        print(json.dumps(document_structure, indent=2, ensure_ascii=False))
        
    except (json.JSONDecodeError, ValueError) as e:
        print(f"[ERROR] Failed to parse LLM response: {e}")
        print(f"[DEBUG] Raw LLM response:\n{llm_response_str}")
        raise ValueError(f"Failed to generate valid structure: {e}")
    
    end_time = time.time()
    print(f"[TIME]  Structure generation took {end_time - start_time:.2f} seconds")
    print("[OK] Auto-structure generation complete")
    
    return state
