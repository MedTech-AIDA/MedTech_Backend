import os
import json
import ast
import logging
from typing import Optional, Union, Dict
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()
google_api_key = os.getenv("GOOGLE_API_KEY")

MODEL_NAME = "gemini-2.0-flash"

# configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

model_available = False
model = None

if google_api_key:
    genai.configure(api_key=google_api_key)
    try:
        genai.get_model(MODEL_NAME)
        model = genai.GenerativeModel(MODEL_NAME)
        model_available = True
        logger.info(f"Connected to model: {MODEL_NAME}")
    except Exception as e:
        logger.error(f"Error accessing model {MODEL_NAME}: {e}")
        logger.error("Please check your API key and model name.")


def _strip_code_fences(text: str) -> str:
    """
    Remove common code-fence wrappers like ```json ... ``` or ``` ... ```
    and remove surrounding single/double quotes.
    """
    t = text.strip()
    # remove triple backticks (with optional "json")
    if t.startswith("```"):
        # drop leading fence and optional language tag
        idx = t.find("\n")
        if idx != -1:
            t = t[idx + 1 :].rstrip()
            if t.endswith("```"):
                t = t[: -3].strip()
    # remove single-line fences like `...`
    if t.startswith("`") and t.endswith("`"):
        t = t[1:-1].strip()
    # strip surrounding quotes if they enclose entire text
    if (t.startswith('"') and t.endswith('"')) or (t.startswith("'") and t.endswith("'")):
        t = t[1:-1].strip()
    return t


def _extract_first_json_object(text: str) -> Optional[str]:
    """
    Find the first balanced JSON object in text by scanning for the first '{'
    and matching braces. Returns substring (including braces) or None.
    """
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def _safe_parse_json_like(s: str):
    """
    Try json.loads, otherwise fall back to ast.literal_eval (safe),
    returning a Python object on success or raise the original exception.
    """
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        # fallback: allow python-literal-like dicts with single quotes, True/False, None, etc.
        try:
            return ast.literal_eval(s)
        except Exception as e:
            raise


def _normalize_mcq_keys(d: Dict) -> Dict:
    """
    Normalize keys to expected canonical keys:
    'Question', 'A', 'B', 'C', 'D' (case-insensitive).
    """
    mapping = {}
    for key, val in d.items():
        k = key.strip().lower()
        if k.startswith("question"):
            mapping["Question"] = val
        elif k == "a":
            mapping["A"] = val
        elif k == "b":
            mapping["B"] = val
        elif k == "c":
            mapping["C"] = val
        elif k == "d":
            mapping["D"] = val
        else:
            # keep other keys as-is (in case model adds metadata)
            mapping[key] = val
    return mapping


def _validate_mcq_structure(d: Dict) -> bool:
    """
    Ensure the MCQ contains at least Question + options A/B/C/D.
    """
    required = {"Question", "A", "B", "C", "D"}
    return required.issubset(set(d.keys()))


def get_followup_for_diagnosis(
    age: int,
    gender: str,
    symptoms: str,
    chat_history: str,
    max_retries: int = 1,
) -> Union[Dict, str, None]:
    """
    Generates a follow-up MCQ (as dict) or returns "Ready for diagnosis".
    Returns:
      - dict: parsed MCQ with keys "Question","A","B","C","D"
      - str: "Ready for diagnosis"
      - None: on error/unrecoverable
    Parameter max_retries controls asking the model once more to reformat if parsing fails.
    """

    if not model_available or model is None:
        logger.error("Model is not available. Cannot generate content.")
        return None

    base_prompt = f"""
You are a top medical diagnosis expert. Your primary goal is to efficiently gather just enough information from the patient to form a likely diagnosis or differential diagnoses. Avoid unnecessary or repetitive questions.

Patient: {age}-year-old {gender.lower()} with initial symptoms: {symptoms}
Conversation history:
{chat_history}

Have you gathered sufficient essential and differentiating information to reasonably proceed towards a diagnosis?

- If YES: reply ONLY with the exact string: Ready for diagnosis
- If NO (you still need one more critical piece of info): ask ONE follow-up question as an MCQ.
  * MCQ must be relevant to the most recent turn and be differentiating medically.
  * Use four options A, B, C, D; option D must be "None of these".
  * Use plain, easy-to-understand language.

Return format MUST be exactly JSON only (no explanation, no markdown), e.g.:
{{"Question":"...","A":"...","B":"...","C":"...","D":"None of these"}}
"""

    try:
        response = model.generate_content(base_prompt)
        raw_text = (response.text or "").strip()
        # normalize the special Ready reply (allow quotes/spaces)
        if raw_text.strip().strip('"').strip("'").lower() == "ready for diagnosis":
            return "Ready for diagnosis"

        cleaned = _strip_code_fences(raw_text)
        json_sub = _extract_first_json_object(cleaned)

        parsed = None
        if json_sub:
            try:
                parsed = _safe_parse_json_like(json_sub)
            except Exception as e:
                logger.warning(f"Initial parse failed: {e}")
                parsed = None
        else:
            # if no JSON substring found, attempt to parse the whole cleaned text
            try:
                parsed = _safe_parse_json_like(cleaned)
            except Exception:
                parsed = None

        # If parse failed, optionally retry once asking the model to reformat strictly as JSON
        attempts = 0
        while parsed is None and attempts < max_retries:
            attempts += 1
            logger.info("Parsing failed — asking model to reformat output strictly as JSON and retrying.")
            reformat_prompt = (
                "The previous response could not be parsed. PLEASE RETURN ONLY the JSON object in this exact format:\n"
                '{"Question":"...","A":"...","B":"...","C":"...","D":"None of these"}\n'
                "Do not include any other text or formatting."
            )
            try:
                response = model.generate_content(cleaned + "\n\n" + reformat_prompt)
                raw_text = (response.text or "").strip()
                if raw_text.strip().strip('"').strip("'").lower() == "ready for diagnosis":
                    return "Ready for diagnosis"
                cleaned = _strip_code_fences(raw_text)
                json_sub = _extract_first_json_object(cleaned)
                if json_sub:
                    parsed = _safe_parse_json_like(json_sub)
                else:
                    parsed = _safe_parse_json_like(cleaned)
            except Exception as e:
                logger.warning(f"Retry attempt failed: {e}")
                parsed = None

        if parsed is None:
            logger.error(f"Could not parse model output. Raw response:\n{raw_text}")
            return None

        # ensure parsed is a dict
        if not isinstance(parsed, dict):
            logger.error("Parsed output is not a JSON object/dict.")
            return None

        parsed = _normalize_mcq_keys(parsed)
        if not _validate_mcq_structure(parsed):
            logger.error(f"MCQ structure invalid or missing keys after normalization: {parsed.keys()}")
            return None

        # Ensure option D equals "None of these" (if model deviated, overwrite)
        parsed["D"] = "None of these"

        return parsed

    except Exception as e:
        logger.exception(f"An API error occurred during content generation: {e}")
        return None
