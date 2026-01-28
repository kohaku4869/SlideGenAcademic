from pydantic import BaseModel
from typing import List, Dict, Any, Optional

class State(BaseModel):
    # Document metadata
    document_title: str = ""
    document_subtitle: str = ""
    document_author: str = ""
    document_institute: str = ""
    
    # Document content
    plain_text: str = ""
    document_structure: List[Dict[str, Any]] = []
    slide_content: list = []
    final_presentation: bytes = b""
    
    # Workflow control
    workflow_mode: str = "auto"
    slide_options: Dict[str, Any] = {}
    
    # Chunking & Organization
    document_outline: list = []
    slide_chunks: List[Dict[str, Any]] = []
    slide_positions: list = []
    slide_context_maps: list = []
    
    # Slide Iteration
    length_slide_chunks: int = 0
    current_slide_text: Dict[str, Any] | str | None = None
    current_slide_index: int = -1
    retry_count: int = 0
    
    # Evaluation
    eval_decision: str = ""  # 'accept' or 'deny'
    evaluation_feedback: str = ""  # Feedback for regeneration
    max_retries: int = 2
    
    # Planning
    slide_plans: list = []
    
    # Legacy/Unused (kept for compatibility or remove if sure)
    docx_file: bytes = b""