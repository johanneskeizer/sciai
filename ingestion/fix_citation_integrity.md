# URGENT: Fix Critical Citation Integrity Failure

## The Problem

SciAI's literature review outputs have **completely broken citations**. Analysis of two production outputs revealed:

### Failure Mode 1: Internal IDs Not Translated (nicotine.md)
- Citations appear as `[C:25657]`, `[C:19784]`, etc.
- These are internal chunk IDs, NOT PMIDs
- They never get translated to actual paper identifiers
- Bibliography lists 32 papers but ZERO are properly cited in text

### Failure Mode 2: Hallucinated PMIDs (vertigo.md)
- LLM wrote citations like `(PMID: 547490)`, `(PMID: 108788)`
- **These PMIDs are fabricated or point to unrelated papers:**
  - "PMID: 547490" → 1979 German UV skin therapy paper
  - "PMID: 108788" → 1979 Romanian infant liver disease paper
  - "PMID: 338324" → 1977 papilledema paper
  - "PMID: 639723" → 1978 Finnish maternity health forms
- The ACTUAL relevant papers (36419521, 38374371, etc.) appear in chunks but are never cited

**Result: 0% citation accuracy in both documents.**

---

## Your Task

### Step 1: Find the Relevant Code

Search for files containing:
- LLM prompt construction (look for "system prompt", "user prompt", template strings)
- Chunk formatting for context (how retrieved chunks are sent to LLM)
- DeepSeek API calls
- Review/Question mode logic
- Markdown output generation

Likely locations:
- Streamlit app files (`app.py`, `main.py`, or similar)
- A `prompts/` or `templates/` directory
- Files with "review", "query", "llm", "generate" in the name

### Step 2: Diagnose Current Implementation

Answer these questions:
1. How are chunks currently labeled when sent to the LLM? (Show the format)
2. What instructions does the LLM receive about citations?
3. Is PMID explicitly passed with each chunk?
4. Is there any post-processing of LLM output?

### Step 3: Implement the Fix

#### A. Fix Chunk Formatting

Each chunk sent to LLM must clearly show its PMID:

```python
# WRONG (current?)
chunk_text = f"C:{chunk_id}: {text}"

# CORRECT
chunk_text = f"[PMID:{pmid}] {text}"
```

#### B. Fix the System/User Prompt

Add explicit citation instructions. Example:

```
You are a scientific literature analyst. You will be given text excerpts from research papers, each labeled with its PMID.

CITATION RULES (MANDATORY):
1. When referencing information from a source, cite it as (PMID: XXXXXXXX)
2. ONLY cite PMIDs that appear in the provided excerpts
3. NEVER invent, guess, or hallucinate PMID numbers
4. If you cannot find a source for a claim, do not make the claim
5. Every factual statement should have a citation

The excerpts you may cite from are:
{formatted_chunks}
```

#### C. Add Citation Validation (Post-Processing)

```python
import re

def validate_citations(llm_response: str, valid_pmids: set[str]) -> dict:
    """
    Validate that all citations in the response are from the provided context.
    
    Returns:
        {
            'valid': bool,
            'cited_pmids': set of PMIDs cited in response,
            'invalid_pmids': set of cited PMIDs not in context,
            'uncited_pmids': set of context PMIDs not cited,
            'citation_count': int
        }
    """
    # Extract all PMID citations from response
    # Handles formats: (PMID: 12345678), (PMID:12345678), PMID: 12345678
    pattern = r'PMID:?\s*(\d{7,8})'
    cited = set(re.findall(pattern, llm_response))
    
    invalid = cited - valid_pmids
    uncited = valid_pmids - cited
    
    return {
        'valid': len(invalid) == 0,
        'cited_pmids': cited,
        'invalid_pmids': invalid,
        'uncited_pmids': uncited,
        'citation_count': len(cited)
    }

def format_chunks_with_pmids(chunks: list[dict]) -> tuple[str, set[str]]:
    """
    Format chunks for LLM context with clear PMID labels.
    
    Args:
        chunks: list of dicts with 'pmid', 'text', 'similarity' keys
    
    Returns:
        (formatted_string, set_of_valid_pmids)
    """
    valid_pmids = set()
    formatted_parts = []
    
    for i, chunk in enumerate(chunks, 1):
        pmid = str(chunk['pmid'])
        valid_pmids.add(pmid)
        similarity = chunk.get('similarity', 0)
        text = chunk['text']
        
        formatted_parts.append(
            f"--- Source {i} [PMID:{pmid}] (relevance: {similarity:.2f}) ---\n{text}\n"
        )
    
    return "\n".join(formatted_parts), valid_pmids
```

#### D. Add Warning/Rejection for Invalid Citations

```python
def process_llm_response(response: str, valid_pmids: set[str]) -> dict:
    """Process and validate LLM response."""
    
    validation = validate_citations(response, valid_pmids)
    
    if not validation['valid']:
        # Log warning
        print(f"WARNING: Response contains invalid citations: {validation['invalid_pmids']}")
        
        # Option 1: Add warning to output
        warning = f"\n\n⚠️ **Citation Warning**: The following PMIDs could not be verified: {validation['invalid_pmids']}\n"
        response = response + warning
        
        # Option 2 (stricter): Reject and retry
        # raise CitationError(f"Invalid PMIDs: {validation['invalid_pmids']}")
    
    # Add citation coverage stats
    stats = f"""
---
## Citation Statistics
- Papers in context: {len(valid_pmids)}
- Papers cited: {len(validation['cited_pmids'])}
- Citation coverage: {len(validation['cited_pmids']) / len(valid_pmids) * 100:.1f}%
"""
    
    return {
        'response': response,
        'validation': validation,
        'stats': stats
    }
```

### Step 4: Update Output Generation

Ensure the markdown output:
1. Only lists papers that were actually cited in the bibliography
2. Or clearly separates "Papers Retrieved" from "Papers Cited"
3. Includes the citation validation stats

---

## Testing

After implementing, test with a simple query and verify:

1. [ ] Each chunk in the prompt shows its PMID clearly
2. [ ] LLM prompt includes explicit citation instructions
3. [ ] Citations in output use format `(PMID: XXXXXXXX)`
4. [ ] All cited PMIDs exist in the retrieved chunks
5. [ ] No hallucinated PMIDs appear
6. [ ] Citation validation report is generated

---

## Priority

**CRITICAL/BLOCKING** - This must be fixed before any content can be published to PD-AI.org. The current outputs contain fabricated academic citations, which is a serious integrity issue.

---

## Files Changed

After completing, list all files modified:

- [ ] `___________` - Chunk formatting
- [ ] `___________` - LLM prompt template  
- [ ] `___________` - Citation validation (new)
- [ ] `___________` - Output generation
