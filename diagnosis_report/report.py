# report.py (refined)
import os
import json
import ast
import logging
from typing import Optional, Dict, Any
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# Configure model (expects GOOGLE_API_KEY in .env)
google_api_key = os.getenv("GOOGLE_API_KEY")
MODEL_NAME = "gemini-2.0-flash"
model = None
try:
    if google_api_key:
        genai.configure(api_key=google_api_key)
        model = genai.GenerativeModel(MODEL_NAME)
        logger.info(f"Configured generative model: {MODEL_NAME}")
    else:
        logger.warning("GOOGLE_API_KEY not set in environment; model will be unavailable.")
except Exception as e:
    logger.exception(f"Failed to initialize model {MODEL_NAME}: {e}")
    model = None


def generate_report_prompt(age, gender, symptoms, chat_history, mapped_diseases) -> str:
    """
    Build the prompt instructing the LLM to return ONLY the JSON report in the
    exact structure required (no explanatory text).
    """
    formatted_symptoms = ", ".join(symptoms if isinstance(symptoms, (list, tuple)) else [str(symptoms)])
    # Keep the sample structure brief but explicit
    sample = {
        "PatientInfo": {"Age": "42 Years", "Gender": "Man"},
        "Recommendation": "Schedule an appointment within 24–48 hours. Seek immediate care for severe symptoms.",
        "Urgency": "Moderate",
        "ReasonForConsultation": "Short description of the patient's presenting complaint.",
        "MainSymptoms": ["symptom1", "symptom2"],
        "TopDiseaseMatches": [
            {
                "Disease1": {
                    "Name1": "Example",
                    "MatchLevel1": "Moderate",
                    "PreHospitalCare1": ["step1", "step2"],
                    "SymptomsToWatch1": ["red flag 1"],
                    "SelfCare1": ["tip1"],
                    "MedicationSuggestion1": ["med1"]
                }
            }
        ]
    }

    return f"""
You are a senior medical AI assistant. Produce a JSON report ONLY — do NOT include any explanation,
markdown, or extra text. The JSON must follow this structure exactly (sample shown):

{json.dumps(sample, indent=2)}

Now generate the report for:
Age: {age}
Gender: {gender}
Symptoms: {formatted_symptoms}

Chat History:
{chat_history}

Mapped diseases (and match levels):
{mapped_diseases}

Requirements:
- Output must be valid JSON ONLY (start with '{{' and end with '}}').
- Keep lines short and crisp (this will be converted to PDF).
- Use easy-to-understand Indian English where appropriate.
- For each disease include pre-hospital care, symptoms to watch, self-care, and medication suggestions.
- End the JSON with 'Urgency' and a clear 'Recommendation'.

Return only the JSON object, nothing else.
"""


# --- Helper functions for robust parsing ---

def _strip_code_fences(text: str) -> str:
    t = text.strip()
    # Remove triple backticks wrappers
    if t.startswith("```"):
        # remove initial fence and optional language marker line
        first_newline = t.find("\n")
        if first_newline != -1:
            t = t[first_newline + 1 :]
        if t.endswith("```"):
            t = t[: -3]
    # Remove single backticks surrounding whole content
    if t.startswith("`") and t.endswith("`"):
        t = t[1:-1]
    # Remove surrounding quotes if they enclose whole text
    if (t.startswith('"') and t.endswith('"')) or (t.startswith("'") and t.endswith("'")):
        t = t[1:-1]
    return t.strip()


def _extract_first_json_object(text: str) -> Optional[str]:
    """
    Find the first balanced JSON object in `text` by scanning for '{' and matching braces.
    Returns substring including braces or None.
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


def _safe_parse_json_like(s: str) -> Any:
    """
    Try to parse JSON strictly; if that fails, safely attempt ast.literal_eval (handles single quotes etc.).
    Raises an exception on failure.
    """
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        # fallback for python-literal-like outputs
        return ast.literal_eval(s)


def _validate_report_structure(obj: Any) -> bool:
    """
    Light validation: ensure top-level is dict and contains expected keys.
    This is intentionally permissive; expand as needed.
    """
    if not isinstance(obj, dict):
        logger.warning("Report parsed but top-level object is not a dict.")
        return False
    expected = {"PatientInfo", "Recommendation", "Urgency", "ReasonForConsultation", "MainSymptoms", "TopDiseaseMatches"}
    # If at least header keys present, we accept. Log missing keys.
    missing = expected - set(obj.keys())
    if missing:
        logger.warning(f"Parsed report is missing keys: {missing}")
        # Not strictly failing — you can tune to be strict
    return True


# --- Public function: final_report ---


def final_report(age, gender, symptoms, chat_history, mapped_diseases, max_retries: int = 1) -> Optional[Dict]:
    """
    Generate and parse the final report via the configured generative model.

    Returns:
      - dict: parsed report JSON if successful
      - None: on unrecoverable error
    """
    if model is None:
        logger.error("Generative model not configured (model is None). Cannot generate report.")
        return None

    prompt = generate_report_prompt(age, gender, symptoms, chat_history, mapped_diseases)

    try:
        response = model.generate_content(prompt)
        raw = (response.text or "").strip()
        logger.info("Received model response (truncated): %s", raw[:400].replace("\n", " "))
    except Exception as e:
        logger.exception("API error while generating report: %s", e)
        return None

    # Clean and attempt to extract JSON
    cleaned = _strip_code_fences(raw)
    json_snip = _extract_first_json_object(cleaned)

    parsed = None
    # Try to parse extracted JSON or cleaned text
    try:
        if json_snip:
            parsed = _safe_parse_json_like(json_snip)
        else:
            parsed = _safe_parse_json_like(cleaned)
    except Exception as e:
        logger.warning("Initial parse failed: %s", e)
        parsed = None

    # Retry once with strict JSON-only instruction if parse failed and retries allowed
    attempts = 0
    while parsed is None and attempts < max_retries:
        attempts += 1
        retry_prompt = (
            "The previous response could not be parsed. PLEASE RETURN ONLY a single JSON object "
            'in the exact structure requested earlier (start with "{" and end with "}"). '
            "Do not include any explanatory text or markdown."
        )
        try:
            response = model.generate_content(cleaned + "\n\n" + retry_prompt)
            raw = (response.text or "").strip()
            cleaned = _strip_code_fences(raw)
            json_snip = _extract_first_json_object(cleaned)
            if json_snip:
                parsed = _safe_parse_json_like(json_snip)
            else:
                parsed = _safe_parse_json_like(cleaned)
            logger.info("Retry parse succeeded.")
        except Exception as e:
            logger.warning("Retry attempt failed: %s", e)
            parsed = None

    if parsed is None:
        logger.error("Could not parse model output as JSON. Raw output:\n%s", raw)
        return None

    # Final structure validation
    if not _validate_report_structure(parsed):
        # still return parsed object for debugging, or change to return None to enforce strictness
        logger.warning("Report structure validation flagged issues; returning parsed object for inspection.")
        # If you prefer to reject invalid structure, return None here.
        # return None

    return parsed


# --- Convenience helper: format report to short text for PDF generation ---


def report_to_string(report: Dict) -> str:
    """
    Convert parsed report dict into a concise, line-broken string suitable for PDF conversion.
    Keeps lines short and groups sections clearly.
    """
    if not isinstance(report, dict):
        raise ValueError("report_to_string expects a dict")

    parts = []
    pi = report.get("PatientInfo", {})
    parts.append(f"Patient: {pi.get('Age','N/A')} | {pi.get('Gender','N/A')}")
    parts.append("")
    parts.append("Reason for consultation:")
    parts.append(report.get("ReasonForConsultation", "N/A"))
    parts.append("")
    parts.append("Main symptoms:")
    for s in report.get("MainSymptoms", []):
        parts.append(f"- {s}")
    parts.append("")
    parts.append("Top disease matches:")
    for i, dm in enumerate(report.get("TopDiseaseMatches", []), start=1):
        # dm is expected to be a dict containing DiseaseX {...}
        if isinstance(dm, dict):
            # get first entry inside this dict
            key, val = next(iter(dm.items()))
            name = None
            if isinstance(val, dict):
                # try to find a Name field inside val
                name = next((v for k, v in val.items() if k.lower().startswith("name")), None)
            parts.append(f"{i}. {name or key}")
            # Add bullets for match level and suggestions where available
            if isinstance(val, dict):
                ml = next((v for k, v in val.items() if k.lower().startswith("matchlevel")), None)
                if ml:
                    parts.append(f"   Match level: {ml}")
                ph = next((v for k, v in val.items() if k.lower().startswith("prehospitalcare")), None)
                if ph:
                    parts.append("   Pre-hospital care:")
                    for p in ph:
                        parts.append(f"     - {p}")
                sc = next((v for k, v in val.items() if k.lower().startswith("selfcare")), None)
                if sc:
                    parts.append("   Self-care:")
                    for p in sc:
                        parts.append(f"     - {p}")
                meds = next((v for k, v in val.items() if k.lower().startswith("medicationsuggestion")), None)
                if meds:
                    parts.append("   Medication suggestions:")
                    for m in meds:
                        parts.append(f"     - {m}")
    parts.append("")
    parts.append("Urgency: " + str(report.get("Urgency", "N/A")))
    parts.append("Recommendation: " + str(report.get("Recommendation", "N/A")))

    # join with newlines, keeping lines relatively short
    return "\n".join(parts)
