import pdfplumber

from pathlib import Path
from pdfplumber.utils import exceptions as pdfplumber_exceptions

def extract_resume_text(pdf_path):
    file_path = Path(pdf_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Resume file not found: {file_path}")

    if file_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a PDF file, got '{file_path.suffix}' for {file_path}")

    text = ""
    try:
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                text += page.extract_text() or ""
    except pdfplumber_exceptions.PdfminerException as exc:
        raise ValueError(f"Invalid or corrupted PDF: {file_path}") from exc

    return text

resume_text = extract_resume_text("fresh.pdf")

print(resume_text)