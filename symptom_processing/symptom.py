# symptom.py (refined)
import os
import json
import ast
import re
import logging
from typing import List, Union, Optional
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# Try to import spacy; if not available we will fall back to simpler heuristics
try:
    import spacy
    SPACY_AVAILABLE = True
except Exception:
    spacy = None
    SPACY_AVAILABLE = False
    logger.warning("spaCy not available; falling back to lightweight extraction heuristics.")

# Configure Google Generative API (model may be optional in some environments)
try:
    import google.generativeai as genai
    google_api_key = os.getenv("GOOGLE_API_KEY")
    if google_api_key:
        genai.configure(api_key=google_api_key)
        MODEL = genai.GenerativeModel("gemini-2.0-flash")
        MODEL_AVAILABLE = True
        logger.info("Configured Google GenerativeModel.")
    else:
        MODEL = None
        MODEL_AVAILABLE = False
        logger.warning("GOOGLE_API_KEY not set; LLM-based symptom clarification will be disabled.")
except Exception as e:
    MODEL = None
    MODEL_AVAILABLE = False
    logger.warning("google.generativeai not available or failed to configure: %s", e)


# ---------- Safe parsing helpers ----------

def _strip_code_fences(text: str) -> str:
    t = (text or "").strip()
    # Remove triple backticks with possible language tag
    if t.startswith("```"):
        # Drop first line (```) and trailing ```
        first_newline = t.find("\n")
        if first_newline != -1:
            t = t[first_newline + 1 :]
        if t.endswith("```"):
            t = t[: -3]
    # Remove surrounding single backticks
    if t.startswith("`") and t.endswith("`"):
        t = t[1:-1]
    # Trim surrounding quotes if present
    if (t.startswith('"') and t.endswith('"')) or (t.startswith("'") and t.endswith("'")):
        t = t[1:-1]
    return t.strip()


def _extract_first_json_array(text: str) -> Optional[str]:
    """
    Extract the first balanced JSON array ([...] ) from text.
    Returns the substring including brackets, or None.
    """
    if not text:
        return None
    start = text.find("[")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def _safe_parse_list(s: str) -> List[str]:
    """
    Attempt to parse a JSON/Python-list-like string to a Python list of strings.
    Raises Exception if parsing fails.
    """
    s = s.strip()
    # Try strict JSON
    try:
        parsed = json.loads(s)
        if isinstance(parsed, list):
            return parsed
        raise ValueError("parsed JSON is not a list")
    except Exception:
        # Safely fallback to ast.literal_eval (handles single quotes, None, True/False)
        parsed = ast.literal_eval(s)
        if isinstance(parsed, list):
            return parsed
        raise ValueError("literal_eval did not return a list")


def _normalize_symptom_token(t: str) -> str:
    """
    Normalizes symptom tokens: strip, lowercase, remove extra punctuation.
    """
    if not isinstance(t, str):
        t = str(t)
    t = t.strip().lower()
    # remove leading/trailing punctuation
    t = re.sub(r"^[^a-z0-9]+|[^a-z0-9]+$", "", t)
    # collapse internal multiple spaces
    t = re.sub(r"\s+", " ", t)
    return t


def _unique_preserve_order(items: List[str]) -> List[str]:
    seen = set()
    out = []
    for it in items:
        if it not in seen:
            seen.add(it)
            out.append(it)
    return out


# ---------- Symptom extraction implementations ----------

def extract_medical_terms(text: str) -> List[str]:
    """
    Try to use spaCy NER or noun-chunk heuristics to extract probable symptom phrases.
    Returns a list of normalized symptom strings (lowercased, deduplicated).
    """
    text = (text or "").strip()
    if not text:
        return []

    candidates: List[str] = []

    if SPACY_AVAILABLE and spacy is not None:
        # Try clinical/scispaCy first (if installed), else fall back to en_core_web_sm
        nlp = None
        for model_name in ("en_core_sci_sm", "en_core_sci_lg", "en_core_web_sm"):
            try:
                nlp = spacy.load(model_name)
                logger.info("Loaded spaCy model: %s", model_name)
                break
            except Exception:
                continue

        if nlp is not None:
            try:
                doc = nlp(text)
                # Prefer entity labels that are likely to represent symptoms
                preferred_labels = {"DISEASE", "CONDITION", "SYMPTOM", "PROBLEM", "DISEASE_OR_SYMPTOM", "SIGN"}
                for ent in doc.ents:
                    if ent.label_.upper() in preferred_labels or len(ent.text.split()) <= 4:
                        candidates.append(ent.text)
                # Also take short noun-chunks as heuristics
                for nc in doc.noun_chunks:
                    nc_text = nc.text.strip()
                    if 1 <= len(nc_text.split()) <= 4 and len(nc_text) > 2:
                        candidates.append(nc_text)
            except Exception as e:
                logger.warning("spaCy processing failed: %s", e)

    # lightweight heuristic fallback (if spaCy not available or found nothing)
    if not candidates:
        # Simple regex-based symptom-like phrase extraction: pick words often used as symptoms
        # This isn't exhaustive but helps when spaCy is missing.
        common_symptom_words = [
            "fever",
            "headache",
            "cough",
            "sore throat",
            "fatigue",
            "nausea",
            "vomiting",
            "diarrhea",
            "dizziness",
            "shortness of breath",
            "breathlessness",
            "chest pain",
            "back pain",
            "abdominal pain",
            "rash",
            "itching",
            "cold",
            "sweating",
        ]
        lowered = text.lower()
        for phrase in common_symptom_words:
            if phrase in lowered:
                candidates.append(phrase)

        # Also collect short adjective+noun patterns: e.g., "severe headache"
        for match in re.findall(r"(?:severe|mild|moderate|chronic|sudden|acute)\s+[a-z]{3,20}", lowered):
            candidates.append(match)

    # Normalize and deduplicate
    normalized = [_normalize_symptom_token(x) for x in candidates if x and len(str(x).strip()) > 1]
    normalized = [x for x in normalized if len(x) > 1]  # filter out trivial tokens
    return _unique_preserve_order(normalized)


def clarify_symptoms(text: str, max_retries: int = 1) -> List[str]:
    """
    Use the LLM to extract symptoms. The model is asked to RETURN ONLY a JSON list,
    like: ["fever", "headache"]. This function safely parses that output and returns a list.
    If the model is not available, returns [].
    """
    if not MODEL_AVAILABLE or MODEL is None:
        logger.warning("LLM model not available; clarify_symptoms will return an empty list.")
        return []

    prompt = (
        "You are a medical expert. Extract only medical symptoms from the sentence below.\n"
        "Respond WITH A SINGLE JSON ARRAY and nothing else. Example: [\"headache\", \"fever\"]\n\n"
        f"Sentence: \"{text}\"\n"
        "Return only the JSON array (no text, no Markdown, no explanation)."
    )

    try:
        resp = MODEL.generate_content(prompt)
        raw = (resp.text or "").strip()
    except Exception as e:
        logger.warning("LLM call failed in clarify_symptoms: %s", e)
        return []

    # Clean and try to extract JSON list
    cleaned = _strip_code_fences(raw)
    json_snip = _extract_first_json_array(cleaned)

    parsed = None
    if json_snip:
        try:
            parsed = _safe_parse_list(json_snip)
        except Exception as e:
            logger.warning("Failed to parse JSON array from model output: %s", e)
            parsed = None
    else:
        # Try parsing the whole cleaned text
        try:
            parsed = _safe_parse_list(cleaned)
        except Exception as e:
            parsed = None

    # Retry once with a strict reformat instruction if parsing failed
    attempts = 0
    while parsed is None and attempts < max_retries:
        attempts += 1
        logger.info("clarify_symptoms: parsing failed, retrying with strict JSON-only instruction.")
        reformat_prompt = (
            cleaned
            + "\n\n"
            + "Previous response could not be parsed. PLEASE RETURN ONLY a JSON array in this exact format:\n"
            '["symptom1","symptom2"]\nDo not include any other text.'
        )
        try:
            resp = MODEL.generate_content(reformat_prompt)
            raw = (resp.text or "").strip()
            cleaned = _strip_code_fences(raw)
            json_snip = _extract_first_json_array(cleaned)
            if json_snip:
                parsed = _safe_parse_list(json_snip)
            else:
                parsed = _safe_parse_list(cleaned)
        except Exception as e:
            logger.warning("clarify_symptoms retry failed: %s", e)
            parsed = None

    if not parsed:
        return []

    # Normalize and return unique list
    normalized = [_normalize_symptom_token(it) for it in parsed if isinstance(it, str) and it.strip()]
    normalized = [x for x in normalized if len(x) > 1]
    return _unique_preserve_order(normalized)


def hybrid_symptom_extraction(text: str) -> List[str]:
    """
    Combine spaCy/heuristic extraction with LLM-based extraction.
    Priority: spaCy/heuristics first, then append LLM-extracted terms that aren't duplicates.
    Returns a deduplicated list preserving order.
    """
    text = (text or "").strip()
    if not text:
        return []

    spacy_terms = []
    try:
        spacy_terms = extract_medical_terms(text)
        logger.debug("spaCy/heuristic terms: %s", spacy_terms)
    except Exception as e:
        logger.warning("extract_medical_terms failed: %s", e)
        spacy_terms = []

    llm_terms = []
    try:
        llm_terms = clarify_symptoms(text)
        logger.debug("LLM-extracted terms: %s", llm_terms)
    except Exception as e:
        logger.warning("clarify_symptoms failed: %s", e)
        llm_terms = []

    # If spaCy returned nothing, rely on LLM. Otherwise merge.
    if not spacy_terms:
        result = llm_terms
    else:
        # Combine preserving order: spaCy terms first, then LLM new items
        combined = list(spacy_terms)
        for t in llm_terms:
            if t not in combined:
                combined.append(t)
        result = combined

    # final cleanup: remove empties, short tokens, etc.
    result = [r for r in result if isinstance(r, str) and len(r) > 1]
    return _unique_preserve_order(result)


# If run as a simple test
if __name__ == "__main__":
    sample = "I have had a severe headache and mild fever for two days with sore throat and some cough."
    print("Hybrid extraction:", hybrid_symptom_extraction(sample))
