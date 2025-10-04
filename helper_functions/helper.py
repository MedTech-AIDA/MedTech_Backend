# helper_pdf.py
from fpdf import FPDF
import logging
import os
import textwrap
from typing import Union, Dict, Any

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def _ensure_text(report: Union[str, Dict, Any]) -> str:
    """
    Ensure `report` is a plain string. If a dict is passed (parsed JSON),
    convert it to a readable, short-line string. Keep it compact for PDF.
    """
    if isinstance(report, str):
        return report
    if isinstance(report, dict):
        # Minimal, robust formatter — keep lines short and human readable.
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
            if isinstance(dm, dict):
                key, val = next(iter(dm.items()))
                # human-friendly name detection
                name = None
                if isinstance(val, dict):
                    name = next((v for k, v in val.items() if k.lower().startswith("name")), None)
                parts.append(f"{i}. {name or key}")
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
        parts.append(f"Urgency: {report.get('Urgency', 'N/A')}")
        parts.append(f"Recommendation: {report.get('Recommendation', 'N/A')}")
        return "\n".join(parts)
    # Fallback to string conversion
    return str(report)


def convert_to_pdf(report: Union[str, Dict, Any], output_pdf_path: str, *, line_width: int = 90) -> bool:
    """
    Convert `report` (string or parsed JSON dict) into a readable PDF.

    Args:
        report: Either a plain text string or a parsed JSON report (dict).
        output_pdf_path: Path to write the resulting PDF file.
        line_width: Approximate character width to wrap lines at for readability.

    Returns:
        True on success, False on failure.
    """
    try:
        text = _ensure_text(report)

        # Normalize newlines and wrap long lines while preserving bullet structure.
        wrapped_lines = []
        for raw_line in text.splitlines():
            stripped = raw_line.rstrip()
            if stripped.startswith("- ") or stripped.strip().startswith("1.") or stripped.strip().startswith("2."):
                # treat as a short bullet — wrap after the dash with indentation
                bullet, _, rest = stripped.partition(" ")
                wrapped = textwrap.wrap(rest, width=line_width)
                if wrapped:
                    wrapped_lines.append(f"{bullet} {wrapped[0]}")
                    for cont in wrapped[1:]:
                        wrapped_lines.append("  " + cont)
                else:
                    wrapped_lines.append(stripped)
            else:
                wrapped = textwrap.wrap(stripped, width=line_width)
                if wrapped:
                    wrapped_lines.extend(wrapped)
                else:
                    wrapped_lines.append("")
        
        # Ensure output directory exists
        out_dir = os.path.dirname(os.path.abspath(output_pdf_path))
        if out_dir and not os.path.exists(out_dir):
            os.makedirs(out_dir, exist_ok=True)

        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()

        # Metadata
        pdf.set_title("Medical Consultation Report")
        pdf.set_author("AI Assistant")

        # Header
        pdf.set_font("Arial", "B", size=16)
        # Using cell width 0 to fill
        pdf.cell(0, 10, txt="Medical Consultation Report", ln=True, align="C")
        pdf.ln(6)

        # Body font
        pdf.set_font("Arial", size=12)
        line_height = 7  # smaller line-height for compact output

        for line in wrapped_lines:
            # fpdf's multi_cell can handle wrapping; but we've pre-wrapped to control width
            pdf.multi_cell(0, line_height, txt=line)
        
        # Footer: page number
        pdf.set_y(-15)
        pdf.set_font("Arial", "I", 8)
        pdf.cell(0, 10, f"Page {pdf.page_no()}", 0, 0, "C")

        # Save
        pdf.output(output_pdf_path)
        logger.info("PDF generated successfully at %s", output_pdf_path)
        return True

    except Exception as e:
        logger.exception("Error generating PDF: %s", e)
        return False
