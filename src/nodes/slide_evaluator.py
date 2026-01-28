# src/nodes/slide_evaluator.py
"""
Slide Evaluator Node

Evaluates generated slides by:
1. Compiling LaTeX to check for errors/warnings
2. Parsing compilation log for issues
3. Returning feedback for slide regeneration if needed
"""

import os
import re
import subprocess
import tempfile
from typing import Dict, Any, List, Tuple, Optional
from src.graph.state import State
from langchain_core.runnables import RunnableConfig


# Maximum retries before accepting slide anyway
MAX_EVALUATION_RETRIES = 2

# Warning patterns to look for in LaTeX log
CRITICAL_ERRORS = [
    r"! LaTeX Error:",
    r"! Undefined control sequence",
    r"! Missing \$ inserted",
    r"! Missing { inserted",
    r"! Missing } inserted", 
    r"! Extra }, or forgotten \$",
    r"! File ended while scanning",
    r"! Emergency stop",
    r"! Package .* Error:",
]

# Warnings that affect aesthetics
AESTHETIC_WARNINGS = [
    r"Overfull \\hbox",
    r"Underfull \\hbox",
    r"Overfull \\vbox",
    r"Underfull \\vbox",
    r"Package hyperref Warning:",
    r"LaTeX Font Warning:",
]

# Fixable issues with suggestions
FIXABLE_ISSUES = {
    r"! Missing \$ inserted": "Math mode error - wrap formulas in $...$ or \\(...\\)",
    r"! Undefined control sequence": "Undefined command - check for typos or missing packages",
    r"Overfull \\hbox": "Content too wide - consider shortening text or using smaller font",
    r"Underfull \\hbox": "Content too narrow - consider adding more text or adjusting layout",
    r"! Missing { inserted": "Unbalanced braces - check { } pairs",
    r"! Missing } inserted": "Unbalanced braces - check { } pairs",
    r"fragile": "Code block without [fragile] option - add [fragile] to frame",
}


def slide_evaluator(state: State, config: RunnableConfig) -> State:
    """
    Evaluates the most recently generated slide by compiling LaTeX.
    
    Returns state with:
    - eval_decision: 'accept' or 'deny'
    - evaluation_feedback: feedback string for regeneration
    """
    print("\n---------------- Executing Node: slide_evaluator ----------------")
    
    configurable = config.get("configurable", {})
    
    # Get current slide info
    current_index = state.current_slide_index
    slide_content = state.slide_content
    
    if not slide_content:
        print("[WARN] No slide content to evaluate")
        state.eval_decision = "accept"
        return state
    
    # Find the current slide's LaTeX
    current_slide = None
    for slide in slide_content:
        if slide.get("index") == current_index:
            current_slide = slide
            break
    
    if not current_slide:
        print(f"[WARN] Could not find slide at index {current_index}")
        state.eval_decision = "accept"
        return state
    
    slide_latex = current_slide.get("latex", "")
    slide_heading = current_slide.get("heading", f"Slide {current_index + 1}")
    
    print(f"Evaluating slide: {slide_heading}")
    
    # Check retry count
    retry_count = state.retry_count
    if retry_count >= MAX_EVALUATION_RETRIES:
        print(f"[WARN] Max retries ({MAX_EVALUATION_RETRIES}) reached. Accepting slide.")
        state.eval_decision = "accept"
        state.retry_count = 0  # Reset for next slide
        return state
    
    # Compile and evaluate
    is_valid, errors, warnings, suggestions = evaluate_latex(slide_latex, state)
    
    if is_valid and not errors:
        print(f"[OK] Slide passed evaluation")
        if warnings:
            print(f"   Minor warnings: {len(warnings)}")
        state.eval_decision = "accept"
        state.retry_count = 0  # Reset for next slide
        state.evaluation_feedback = ""
    else:
        print(f"[ERROR] Slide failed evaluation")
        print(f"   Errors: {len(errors)}")
        print(f"   Warnings: {len(warnings)}")
        
        # Build feedback for regeneration
        feedback = _build_feedback(errors, warnings, suggestions, slide_latex)
        
        state.eval_decision = "deny"
        state.retry_count = retry_count + 1
        state.evaluation_feedback = feedback
        
        print(f"   Retry count: {state.retry_count}/{MAX_EVALUATION_RETRIES}")
    
    return state


def evaluate_latex(slide_latex: str, state: State) -> Tuple[bool, List[str], List[str], List[str]]:
    """
    Compiles a single slide's LaTeX wrapped in a minimal document.
    Returns (is_valid, errors, warnings, suggestions)
    """
    errors = []
    warnings = []
    suggestions = []
    
    # Build minimal compilable document
    test_document = _create_test_document(slide_latex, state)
    
    # Write to temp file
    with tempfile.TemporaryDirectory() as tmpdir:
        tex_path = os.path.join(tmpdir, "test_slide.tex")
        log_path = os.path.join(tmpdir, "test_slide.log")
        
        with open(tex_path, "w", encoding="utf-8") as f:
            f.write(test_document)
        
        # Run pdflatex
        try:
            result = subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "test_slide.tex"],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=30,
                encoding="utf-8",
                errors="replace"
            )
            
            # Read log file for detailed analysis
            log_content = ""
            if os.path.exists(log_path):
                with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                    log_content = f.read()
            
            # Parse errors and warnings
            errors, warnings = _parse_latex_log(log_content, result.returncode != 0)
            
            # Add suggestions based on errors
            for error in errors:
                for pattern, suggestion in FIXABLE_ISSUES.items():
                    if re.search(pattern, error, re.IGNORECASE):
                        if suggestion not in suggestions:
                            suggestions.append(suggestion)
            
            is_valid = result.returncode == 0 and len(errors) == 0
            
        except subprocess.TimeoutExpired:
            errors.append("Compilation timeout - LaTeX took too long")
            is_valid = False
        except FileNotFoundError:
            print("[WARN] pdflatex not found - skipping LaTeX validation")
            is_valid = True  # Can't validate, assume OK
        except Exception as e:
            print(f"[WARN] LaTeX evaluation error: {e}")
            is_valid = True  # Can't validate, assume OK
    
    return is_valid, errors, warnings, suggestions


def _create_test_document(slide_latex: str, state: State) -> str:
    """Creates a minimal Beamer document for testing a single slide."""
    
    # Detect if slide needs fragile
    needs_fragile = "lstlisting" in slide_latex or "verbatim" in slide_latex
    
    # Add [fragile] if needed but not present
    if needs_fragile and "[fragile]" not in slide_latex:
        slide_latex = slide_latex.replace("\\begin{frame}", "\\begin{frame}[fragile]", 1)
    
    doc_title = state.document_title or "Test"
    
    return f"""\\documentclass[10pt]{{beamer}}
\\usepackage[utf8]{{inputenc}}
\\usepackage[T5]{{fontenc}}
\\usepackage{{amsmath, amssymb, booktabs, graphicx}}
\\usepackage{{listings}}
\\usepackage{{tikz}}

\\usetheme{{Madrid}}

\\title{{{doc_title}}}

\\begin{{document}}

{slide_latex}

\\end{{document}}
"""


def _parse_latex_log(log_content: str, has_error_code: bool) -> Tuple[List[str], List[str]]:
    """Parses LaTeX log file for errors and warnings."""
    errors = []
    warnings = []
    
    lines = log_content.split("\n")
    
    for i, line in enumerate(lines):
        # Check for critical errors
        for pattern in CRITICAL_ERRORS:
            if re.search(pattern, line):
                # Get context (next few lines often have details)
                context = " ".join(lines[i:i+3]).strip()
                if context not in errors:
                    errors.append(context[:200])  # Limit length
                break
        
        # Check for aesthetic warnings
        for pattern in AESTHETIC_WARNINGS:
            if re.search(pattern, line):
                if line.strip() not in warnings:
                    warnings.append(line.strip()[:150])
                break
    
    # If pdflatex returned error code but we found no specific errors
    if has_error_code and not errors:
        errors.append("Unknown LaTeX compilation error")
    
    return errors, warnings


def _build_feedback(errors: List[str], warnings: List[str], 
                   suggestions: List[str], original_latex: str) -> str:
    """Builds feedback string for slide regeneration."""
    feedback_parts = []
    
    if errors:
        feedback_parts.append("## CRITICAL ERRORS (must fix):")
        for i, error in enumerate(errors[:5], 1):  # Limit to 5
            feedback_parts.append(f"{i}. {error}")
    
    if suggestions:
        feedback_parts.append("\n## SUGGESTIONS:")
        for suggestion in suggestions[:3]:
            feedback_parts.append(f"- {suggestion}")
    
    if warnings and not errors:  # Only show warnings if no errors
        feedback_parts.append("\n## WARNINGS (improve if possible):")
        for warning in warnings[:3]:
            feedback_parts.append(f"- {warning}")
    
    feedback_parts.append("\n## ORIGINAL LATEX (has issues):")
    feedback_parts.append(f"```latex\n{original_latex[:500]}...\n```")
    
    return "\n".join(feedback_parts)
