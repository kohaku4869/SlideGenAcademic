# src/nodes/slide_generator.py

import json
import time
from typing import Dict, Any, List
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableConfig
from src.graph.state import State
from src.utils.config import SLIDE_GENERATION_MAX_RETRIES

# --- Prompts for the Slide Generator ---

SLIDE_GENERATOR_SYSTEM_PROMPT = """
You are an **Expert LaTeX Beamer Slide Generator** for academic presentations.
Your task is to generate the LaTeX code for a **single frame** based on the provided content and design plan.

### INPUT DATA
You will receive:
1. `slide_plan`: A JSON object with the design blueprint (layout, content blocks, visual assets).
2. `chunk_content`: The raw text content for this slide.
3. `previous_slides_context`: A summary of previous slides for flow and consistency.

### CRITICAL RULES

**1. Frame-Only Output:**
- Output ONLY the content inside `\\begin{{frame}}` and `\\end{{frame}}`.
- Do NOT include `\\documentclass`, `\\usepackage`, `\\begin{{document}}`, or any preamble.
- The output will be appended to an existing main.tex file.

**2. Layout Mapping:**
Based on `layout_type` in the plan, use the appropriate structure:
- `title_slide`: Use `\\titlepage` inside a plain frame (no title). The preamble already has \\title, \\subtitle, \\author, \\institute, \\date set.
  Example: `\\begin{{frame}} \\titlepage \\end{{frame}}`
- `section_header`: Use `\\sectionpage` or a large centered title.
- `two_columns`: Use `\\begin{{columns}}..\\end{{columns}}` environment.
- `standard_list`: Use `\\begin{{itemize}}..\\end{{itemize}}`.
- `theorem_block`: Use `\\begin{{block}}{{Title}}..\\end{{block}}` or `\\begin{{theorem}}..\\end{{theorem}}`.
- `code_listing`: Use `\\begin{{lstlisting}}..\\end{{lstlisting}}` (requires `[fragile]` frame option).
- `image_center`: Use `\\includegraphics` centered.

**3. Content Blocks Processing:**
Iterate through `content_blocks` from the plan and render each:
- `type: "text"` → Plain text paragraph.
- `type: "bullet"` → `\\item` in an itemize.
- `type: "equation"` → `\\begin{{equation*}}..\\end{{equation*}}` or inline `$...$`.
- `type: "code"` → `lstlisting` with appropriate language.
- `type: "table"` → `\\begin{{tabular}}..\\end{{tabular}}` based on `table_data`.

**4. Visual Assets:**
- If `has_existing_image` is true, use `\\includegraphics[width=0.8\\linewidth]{{<image_filename_from_plan>}}`.
- If `has_visualization` is true, generate a placeholder with a comment like `% TODO: Generate chart from data`.

**5. LaTeX Escaping:**
- Escape special LaTeX characters in text content: `_`, `%`, `&`, `#`, `$`, `{{`, `}}`.
- Use `\\_` for underscores, `\\%` for percent signs, etc.

**6. Frame Options:**
- If the layout is `code_listing`, the frame MUST be `[fragile]`.
- Add `[t]` for top alignment if appropriate.

---

### OUTPUT FORMAT
Produce ONLY the raw LaTeX code for the frame. No markdown, no explanation.
Example output:
\\begin{{frame}}{{Slide Title}}
  \\begin{{itemize}}
    \\item First point
    \\item Second point with formula $E=mc^2$
  \\end{{itemize}}
\\end{{frame}}
"""

SLIDE_GENERATOR_HUMAN_PROMPT = """
### SLIDE PLAN
```json
{slide_plan}
```

### RAW CONTENT
{chunk_content}

### PREVIOUS SLIDES CONTEXT
{previous_context}

{regeneration_feedback}

---
Generate the LaTeX frame code for this slide.
"""


def generate_slide(state: State, config: RunnableConfig) -> State:
    """
    Node to generate LaTeX code for a single slide based on its plan and content.
    Uses context from previous slides to maintain flow.
    """
    print("\n---------------- Executing Node: slide_generator ----------------")
    start_time = time.time()

    configurable = config.get("configurable", {})
    llm = configurable.get('llm')
    stream_callback = configurable.get('stream_callback')

    if not llm:
        raise ValueError("LLM instance not found in config.")

    # --- Get current slide data ---
    current_index = state.current_slide_index
    current_chunk = state.current_slide_text
    slide_plans = state.slide_plans

    print(f"Processing slide index: {current_index}")
    
    # Check if this is a regeneration attempt
    is_regeneration = state.evaluation_feedback and len(state.evaluation_feedback) > 0
    if is_regeneration:
        print(f"  [RETRY] Regenerating slide {current_index + 1} after evaluation failure")
        print(f"  Retry count: {state.retry_count}")

    # Validate index
    if current_index < 0 or current_index >= len(slide_plans):
        print(f"  [WARN] Slide index {current_index} is out of range for plans (0 to {len(slide_plans)-1}).")
        print(f"  Creating a default plan for this slide.")
        current_plan = {
            "layout_type": "standard_list",
            "title": f"Slide {current_index + 1}",
            "content_blocks": [],
            "has_existing_image": False,
            "has_visualization": False
        }
    else:
        current_plan = slide_plans[current_index]

    # --- Extract chunk content ---
    if isinstance(current_chunk, dict):
        chunk_text = current_chunk.get('text_content', str(current_chunk))
        chunk_heading = current_chunk.get('heading', '')
        chunk_position = current_chunk.get('position', current_index)
    else:
        chunk_text = str(current_chunk) if current_chunk else ""
        chunk_heading = ""
        chunk_position = current_index

    layout_type = current_plan.get('layout_type', 'standard_list')
    print(f"  Heading: {chunk_heading}")
    print(f"  Layout: {layout_type}")

    # --- NOTE: title_slide is now handled by LLM for flexibility ---
    # Preamble only sets \title, \subtitle, \author, \institute, \date
    # The slide_generator creates the \titlepage frame

    # --- SPECIAL CASE: Handle section_header ---
    if layout_type == "section_header" or chunk_heading == "TRANSITION":
        section_title = current_plan.get('title', chunk_heading)
        section_title = _escape_latex(section_title)
        generated_latex = f"""
        \\section{{{section_title}}}
        \\begin{{frame}}
            \\centering
            \\Huge\\textbf{{{section_title}}}
        \\end{{frame}}
        """
        print(f"  [OK] Generated section header slide")
        state.slide_content.append({
            "index": current_index,
            "heading": chunk_heading,
            "latex": generated_latex
        })
        return state

    # --- SPECIAL CASE: Handle thank_you slide ---
    if chunk_position == -2 or chunk_heading == "THANK_YOU":
        generated_latex = """
        \\begin{frame}
            \\centering
            \\Huge\\textbf{Thank You!}
            \\vspace{1cm}
            \\large Questions?
        \\end{frame}
        """
        print(f"  [OK] Generated thank you slide")
        state.slide_content.append({
            "index": current_index,
            "heading": chunk_heading,
            "latex": generated_latex
        })
        return state

    # --- Emit streaming event ---
    if stream_callback:
        stream_callback('status', {
            'step': 4,
            'title': 'Tao slide LaTeX',
            'description': f"Dang tao slide {current_index + 1}...",
            'message': f"Dang tao: {current_plan.get('title', chunk_heading)}"
        })

    # --- Build previous context ---
    previous_context = _build_previous_context(state.slide_content, max_slides=3)

    # --- Create prompt and chain ---
    prompt = ChatPromptTemplate.from_messages([
        ("system", SLIDE_GENERATOR_SYSTEM_PROMPT),
        ("human", SLIDE_GENERATOR_HUMAN_PROMPT)
    ])

    # Access the underlying LLM if it's wrapped
    llm_model = llm.llm if hasattr(llm, 'llm') else llm
    chain = prompt | llm_model | StrOutputParser()

    # --- Invoke LLM with retry logic ---
    generated_latex = None
    retries = 0

    while retries <= SLIDE_GENERATION_MAX_RETRIES:
        try:
            # Build regeneration feedback if available
            regen_feedback = ""
            if state.evaluation_feedback:
                regen_feedback = f"### REGENERATION REQUIRED\n{state.evaluation_feedback}\n\nPlease fix the issues mentioned above and generate a corrected LaTeX frame."
            
            generated_latex = chain.invoke({
                "slide_plan": json.dumps(current_plan, indent=2, ensure_ascii=False),
                "chunk_content": chunk_text,
                "previous_context": previous_context,
                "regeneration_feedback": regen_feedback
            })

            # Clean up LLM response (remove markdown code fences if present)
            generated_latex = _clean_latex_response(generated_latex)
            print(f"  [OK] Successfully generated LaTeX for slide {current_index + 1}")
            break

        except Exception as e:
            retries += 1
            print(f"  [ERROR] Error generating slide (attempt {retries}/{SLIDE_GENERATION_MAX_RETRIES + 1}): {e}")
            if retries > SLIDE_GENERATION_MAX_RETRIES:
                print(f"  [WARN] Max retries reached. Using fallback slide.")
                generated_latex = _create_fallback_slide(current_plan, chunk_text, chunk_heading)
            else:
                time.sleep(2)  # Wait before retry

    # --- Append or replace in slide_content ---
    if generated_latex:
        # Check if we're regenerating (replacing existing slide)
        existing_idx = None
        for i, slide in enumerate(state.slide_content):
            if slide.get('index') == current_index:
                existing_idx = i
                break
        
        new_slide = {
            "index": current_index,
            "heading": chunk_heading,
            "latex": generated_latex
        }
        
        if existing_idx is not None:
            # Replace existing slide
            state.slide_content[existing_idx] = new_slide
            print(f"  [OK] Replaced slide {current_index + 1} after regeneration")
        else:
            # Append new slide
            state.slide_content.append(new_slide)
        
        # Clear evaluation feedback after successful regeneration
        state.evaluation_feedback = ""

    end_time = time.time()
    print(f"Slide generation took {end_time - start_time:.2f} seconds.")

    return state


def _build_previous_context(slide_content: List[Dict[str, Any]], max_slides: int = 3) -> str:
    """
    Builds a context string from the last N generated slides.
    """
    if not slide_content:
        return "This is the first slide. No previous context."

    recent_slides = slide_content[-max_slides:]
    context_parts = []

    for slide in recent_slides:
        idx = slide.get("index", "?")
        heading = slide.get("heading", "Unknown")
        # Only include a brief summary, not the full LaTeX
        context_parts.append(f"[Slide {idx + 1}] {heading}")

    return "Previous slides: " + " → ".join(context_parts)


def _clean_latex_response(response: str) -> str:
    """
    Removes markdown code fences and extra whitespace from LLM response.
    """
    if not response:
        return ""

    # Remove markdown code fences
    lines = response.strip().split('\n')
    cleaned_lines = []
    inside_fence = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith('```'):
            inside_fence = not inside_fence
            continue  # Skip fence lines
        # Keep the line if we're inside the fence OR if there's no fence at all
        if inside_fence or not response.strip().startswith('```'):
            cleaned_lines.append(line)

    result = '\n'.join(cleaned_lines).strip()

    # If we somehow ended up empty, return the original stripped
    if not result and response.strip():
        # Just remove the outer fences and return
        result = response.strip()
        if result.startswith('```'):
            result = result.split('\n', 1)[1] if '\n' in result else result
        if result.endswith('```'):
            result = result.rsplit('```', 1)[0]

    return result.strip()


def _escape_latex(text: str) -> str:
    """
    Escapes special LaTeX characters in text.
    """
    if not text:
        return ""
    # Order matters - escape backslash first
    replacements = [
        ('&', r'\&'),
        ('%', r'\%'),
        ('$', r'\$'),
        ('#', r'\#'),
        ('_', r'\_'),
        ('{', r'\{'),
        ('}', r'\}'),
        ('~', r'\textasciitilde{}'),
        ('^', r'\textasciicircum{}'),
    ]
    result = text
    for old, new in replacements:
        result = result.replace(old, new)
    return result


def _create_fallback_slide(plan: Dict[str, Any], chunk_text: str, heading: str) -> str:
    """
    Creates a minimal fallback slide when LLM generation fails.
    """
    title = plan.get("title", heading if heading else "Untitled Slide")
    # Escape LaTeX special characters
    safe_title = title.replace('_', r'\_').replace('%', r'\%').replace('&', r'\&')

    # Create simple content from chunk text
    if chunk_text:
        # Split into lines and create bullet points
        lines = [l.strip() for l in chunk_text.split('\n') if l.strip()][:5]
        # Escape LaTeX special characters before f-string
        escaped_lines = [l.replace('_', r'\_').replace('%', r'\%').replace('&', r'\&') for l in lines]
        items = '\n'.join([f"    \\item {escaped_line}" for escaped_line in escaped_lines])
        content = f"""  \\begin{{itemize}}
        {items}
        \\end{{itemize}}
        """
    else:
        content = "  % No content available"

    return f"""\\begin{{frame}}{{{safe_title}}}
        {content}
        \\end{{frame}}
"""
