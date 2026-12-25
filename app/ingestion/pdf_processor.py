from pathlib import Path

import pymupdf


def extract_pdf_pages(file_path: str | Path) -> list[dict]:
    """
    Extract text from every page of a PDF document.

    Returns page content with document name and original page number.
    """

    pdf_path = Path(file_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF document not found: {pdf_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF documents are supported.")

    try:
        with pymupdf.open(pdf_path) as pdf:

            if pdf.is_encrypted and not pdf.authenticate(""):
                raise ValueError("The PDF is password-protected.")

            extracted_pages = []

            for page_number, page in enumerate(pdf, start=1):

                text = page.get_text("text", sort=False).strip() # changes all langauges in left side

                page_data = {
                    "document_name": pdf_path.name,
                    "page_number": page_number,
                    "text": text,
                    "has_text": bool(text),
                }

                extracted_pages.append(page_data)

            return extracted_pages

    except pymupdf.FileDataError as error:
        raise ValueError(f"Unable to process PDF: {error}") from error
