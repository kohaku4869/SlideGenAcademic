# src/nodes/slide_planner.py

import json
from typing import List, Dict, Any
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from src.graph.state import State
from langchain_core.runnables import RunnableConfig
from src.utils.config import PLANNING_BATCH_SIZE
import time

# --- Prompts for the Slide Planner ---

SLIDE_PLANNER_SYSTEM_PROMPT = """
You are an expert **Academic Presentation Architect** specializing in LaTeX Beamer.
Your task is to convert raw content chunks into a structural engineering plan (`BeamerSlidePlan`) for a professional presentation.

### INPUT DATA
You will receive:
1. `current_batch`: A list of content chunks (text) to process. Note that image placeholders like `<<IMG_REF:filename.png>>` may appear in the text.
2. `previous_context`: A summary of the previous slides to ensure logical flow.

### DECISION MAKING RULES (CRITICAL)

**1. Visual Asset Priority (STRICT ORDER):**
You must analyze the content to determine the best visual aid. Follow this priority:

* **PRIORITY 1: EXISTING IMAGE (Highest)**
    * **Check:** Does the text contain a placeholder like `<<IMG_REF:filename.png>>`?
    * **Action:** If found, you MUST use this image. Set `has_existing_image: true` and extract the filename.
    * **Constraint:** Do NOT attempt to generate a new chart/table if an existing image is present (unless the text explicitly compares the image to new data).

* **PRIORITY 2: GENERATED CHART (Data Trends)**
    * **Check:** Does the text contain numerical data showing *trends, distributions, or comparisons* (e.g., "Revenue increased by 20%", "A=50%, B=30%")?
    * **Action:** Set `has_visualization: true` and define `visualization_plan`.
    * **Types:**
        * `bar_chart`: Comparisons between categories.
        * `line_chart`: Time-series or trends.
        * `pie_chart`: Proportions/Percentages.

* **PRIORITY 3: GENERATED TABLE (Precision)**
    * **Check:** Does the text contain a *matrix of data, precise metric comparisons, or feature lists*?
    * **Action:** Use a `content_block` of type `"table"`.

**2. Layout Strategy:**
Choose the best `layout_type` based on content density and visuals:
- `title_slide`: Only for the very first slide.
- `section_header`: If the chunk is a Level 1 header.
- `two_columns`: **Default choice** for Academic slides. Use for "Text vs Image", "Text vs Chart", or "Comparison".
- `image_center`: Use ONLY if there is a large, detailed existing image (`IMG_REF`) with very little text.
- `standard_list`: For simple bullet points with no visuals.
- `theorem_block`: If content is a definition, theorem, lemma, or proof.
- `code_listing`: If content contains programming code.

**3. Technical Constraints:**
- **Code:** If the slide contains a code block, set `latex_config.is_fragile: true`.
- **Math:** Identify mathematical formulas in text and keep them as raw LaTeX (e.g., $E=mc^2$).
- **Summarization:** Do not copy-paste long text. Summarize into concise bullet points.

---

### OUTPUT FORMAT (JSON ONLY)
Output a JSON object with a list of plans. No markdown.

```json
{{
  "plans": [
    {{
      "slide_index": <integer>,
      "title": "<Concise Slide Title>",
      "breadcrumbs": "<Chapter > Section>",
      "layout_type": "<two_columns|standard_list|theorem_block|code_listing|image_center|section_header|title_slide>",

      "content_blocks": [
        {{ "type": "text", "content": "Introductory sentence..." }},
        {{ "type": "bullet", "content": "Key point 1" }},
        {{
          "type": "table",
          "caption": "Comparison Results",
          "table_data": {{
             "headers": ["Model", "Accuracy", "Time"],
             "rows": [ ["CNN", "90%", "10ms"], ["RNN", "85%", "15ms"] ]
          }}
        }},
        {{ "type": "code", "language": "python", "content": "def func(): pass" }},
        {{ "type": "equation", "content": "x = \\\\frac{{-b \\\\pm \\\\sqrt{{\\\\Delta}}}}{{2a}}" }}
      ],

      "has_existing_image": <boolean>,
      "existing_image_filename": "<filename.png or null>",
      "image_caption": "<Caption from text>",

      "has_visualization": <boolean>,
      "visualization_plan": {{
        "type": "<bar_chart|line_chart|pie_chart|none>",
        "caption": "<Figure Caption>",
        "data": {{
          "labels": ["Label A", "Label B"],
          "values": [10, 20]
        }}
      }},

      "latex_config": {{
        "is_fragile": <true/false>,
        "block_title": "<Title if using block layout>"
      }},

      "reasoning": "Context string explaining why you chose this layout."
    }}
  ]
}}
```
"""

SLIDE_PLANNER_HUMAN_PROMPT = """
### CURRENT BATCH OF CONTENT CHUNKS
Process these {batch_size} slide chunks and create a plan for each:

{chunks_json}

### PREVIOUS CONTEXT
{previous_context}

---
Generate a JSON object with a "plans" array containing one plan per chunk above.
"""


def planning_slide(state: State, config: RunnableConfig) -> State:
    """
    Analyzes all slide content in manageable batches to create a design
    plan for every slide, using the new Academic Beamer planning system.
    """
    print("\n---------------- Executing Node: slide_planner (Batch Mode) ----------------")

    start_time = time.time()
    configurable = config["configurable"]
    llm = configurable.get('llm')
    
    # Emit streaming event
    stream_callback = configurable.get('stream_callback')
    if stream_callback:
        stream_callback('status', {
            'step': 3,
            'title': 'Thiết kế slide',
            'description': 'Đang lập kế hoạch thiết kế cho các slide...',
            'message': 'Đang phân tích nội dung để thiết kế slide'
        })
    
    if not llm:
        raise ValueError("LLM instance not found in config.")

    slide_chunks = state.slide_chunks
    slide_context_maps = state.slide_context_maps
    document_structure = state.document_structure
    
    if not slide_chunks:
        print("WARNING: No slide chunks found. Skipping planning.")
        state.slide_plans = []
        return state
    
    # --- AUTO-CREATE INTRO SLIDE IF MISSING ---
    first_chunk = slide_chunks[0] if slide_chunks else {}
    if first_chunk.get('position', 0) != 0:
        print("[WARN] First chunk is not an intro slide. Creating intro slide...")
        
        # Get title from state first, then fallback to document structure
        title = state.document_title
        if not title:
            if isinstance(document_structure, dict):
                title = document_structure.get('title', 'Presentation Title')
            elif isinstance(document_structure, list) and len(document_structure) > 0:
                title = document_structure[0].get('title', 'Presentation Title') if isinstance(document_structure[0], dict) else 'Presentation Title'
            else:
                title = 'Presentation Title'
        
        # Get other metadata from state
        subtitle = state.document_subtitle or "Overview"
        author = state.document_author or ""
        institute = state.document_institute or ""
        
        # Build intro text content with available metadata
        intro_text_parts = [f"Title: {title}"]
        if subtitle:
            intro_text_parts.append(f"Subtitle: {subtitle}")
        if author:
            intro_text_parts.append(f"Author: {author}")
        if institute:
            intro_text_parts.append(f"Institute: {institute}")
        
        # Create intro chunk with rich metadata
        intro_chunk = {
            'position': 0,
            'heading': 'INTRO',
            'text_content': "\n".join(intro_text_parts)
        }
        
        # Insert at beginning
        slide_chunks.insert(0, intro_chunk)
        print(f"[OK] Created intro slide with title: {title}")
    
    # --- REMOVE DUPLICATE THANK YOU SLIDES ---
    thank_you_positions = []
    for i, chunk in enumerate(slide_chunks):
        if chunk.get('position') == -2 or chunk.get('heading') == 'THANK_YOU':
            thank_you_positions.append(i)
    
    if len(thank_you_positions) > 1:
        print(f"[WARN] Found {len(thank_you_positions)} thank you slides at positions: {thank_you_positions}")
        for pos in reversed(thank_you_positions[:-1]):
            print(f"   Removing duplicate thank you slide at index {pos}")
            slide_chunks.pop(pos)
        print(f"[OK] Kept only the last thank you slide")
    
    # Update state with cleaned chunks
    state.slide_chunks = slide_chunks
    
    # Recreate or update context maps to match current chunks
    if not slide_context_maps or len(slide_context_maps) != len(slide_chunks):
        print(f"[WARN]  Context maps mismatch (maps: {len(slide_context_maps)}, chunks: {len(slide_chunks)}). Regenerating...")
        slide_context_maps = []
        for i, chunk in enumerate(slide_chunks):
            heading = chunk.get('heading', '')
            position = chunk.get('position', i)
            
            if position == 0 or i == 0:
                context = f"[Slide {i+1}] INTRO SLIDE"
            elif heading == 'TRANSITION' or position == -1:
                context = f"[Slide {i+1}] TRANSITION SLIDE"
            elif heading == 'THANK_YOU' or position == -2:
                context = f"[Slide {i+1}] THANK YOU SLIDE"
            else:
                context = f"[Slide {i+1}] {heading}"
            slide_context_maps.append(context)

    # Create prompt and chain
    prompt = ChatPromptTemplate.from_messages([
        ("system", SLIDE_PLANNER_SYSTEM_PROMPT),
        ("human", SLIDE_PLANNER_HUMAN_PROMPT)
    ])

    # Use StrOutputParser since we expect JSON string output
    chain = prompt | llm.llm | StrOutputParser()

    # --- BATCH PROCESSING LOGIC ---
    total_slides = len(slide_chunks)
    all_slide_plans = []
    previous_context = "This is the first batch. No previous slides."
    
    print(f"Total slides to plan: {total_slides}. Processing in batches of {PLANNING_BATCH_SIZE}.")

    try:
        for i in range(0, total_slides, PLANNING_BATCH_SIZE):
            # Get the current batch of chunks
            batch_chunks = slide_chunks[i : i + PLANNING_BATCH_SIZE]
            batch_start_num = i + 1
            batch_end_num = min(i + PLANNING_BATCH_SIZE, total_slides)
            
            print(f"  -> Processing batch: slides {batch_start_num}-{batch_end_num}...")

            # Prepare chunks with their index for the LLM
            chunks_with_index = []
            for j, chunk in enumerate(batch_chunks):
                chunks_with_index.append({
                    "slide_index": i + j + 1,
                    "position": chunk.get('position'),
                    "heading": chunk.get('heading', ''),
                    "text_content": chunk.get('text_content', ''),
                    "context_map": slide_context_maps[i + j] if (i + j) < len(slide_context_maps) else ""
                })
            
            # Invoke the chain
            llm_response_str = chain.invoke({
                "batch_size": len(batch_chunks),
                "chunks_json": json.dumps(chunks_with_index, indent=2, ensure_ascii=False),
                "previous_context": previous_context
            })
            
            # Parse JSON response
            try:
                # Find JSON in response
                start_idx = llm_response_str.find('{')
                end_idx = llm_response_str.rfind('}')
                
                if start_idx == -1 or end_idx == -1:
                    raise ValueError("Could not find JSON object in response")
                
                json_str = llm_response_str[start_idx:end_idx + 1]
                parsed_response = json.loads(json_str, strict=False)
                
                batch_plans = parsed_response.get('plans', [])
                
                if not batch_plans:
                    print(f"     [WARN]  No plans found in response. Creating defaults for this batch.")
                    batch_plans = [{"slide_index": i + j + 1, "layout_type": "standard_list", "content_blocks": [], "reasoning": "Default plan"} for j in range(len(batch_chunks))]
                
                all_slide_plans.extend(batch_plans)
                print(f"     [OK] Parsed {len(batch_plans)} plans from this batch.")
                
                # Update previous context for next batch
                if batch_plans:
                    last_plan = batch_plans[-1]
                    previous_context = f"Previous batch ended with slide '{last_plan.get('title', 'Unknown')}' using layout '{last_plan.get('layout_type', 'unknown')}'."
                
            except (json.JSONDecodeError, ValueError) as e:
                print(f"     [ERROR] Failed to parse LLM response: {e}")
                print(f"     Raw response: {llm_response_str[:500]}...")
                # Create default plans for this batch
                default_plans = [{"slide_index": i + j + 1, "layout_type": "standard_list", "content_blocks": [], "reasoning": "Default plan due to parse error"} for j in range(len(batch_chunks))]
                all_slide_plans.extend(default_plans)

        print(f"\n  -> Successfully generated plans for all {len(all_slide_plans)} slides.")
        state.slide_plans = all_slide_plans
        state.slide_context_maps = slide_context_maps

    except Exception as e:
        print(f"  -> FAILED during batch planning. Error: {e}")
        import traceback
        traceback.print_exc()
        # As a fallback, create default plans for all slides.
        default_plan = {"layout_type": "standard_list", "content_blocks": [], "reasoning": "Default plan due to error"}
        state.slide_plans = [{"slide_index": i + 1, **default_plan} for i in range(len(slide_chunks))]
        state.slide_context_maps = slide_context_maps
        print(f"  -> Created {len(state.slide_plans)} default plans as a fallback.")

    end_time = time.time()
    print(f"Planning completed in {end_time - start_time:.2f} seconds.")
    print("Slide planning process complete.")
    return state