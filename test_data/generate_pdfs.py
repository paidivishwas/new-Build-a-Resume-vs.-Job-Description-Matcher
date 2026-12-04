#!/usr/bin/env python3
"""
Generate PDF resumes from text files for testing.
Run: python generate_pdfs.py
"""
from pathlib import Path
from fpdf import FPDF


def text_to_pdf(txt_path: Path, pdf_path: Path):
    """Convert a text file to a simple PDF."""
    with open(txt_path, 'r', encoding='utf-8') as f:
        text = f.read()

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)

    # Effective page width
    epw = pdf.w - pdf.l_margin - pdf.r_margin

    # Split into lines and add to PDF
    for line in text.split('\n'):
        # Handle long lines by wrapping
        safe_line = line.encode('latin-1', 'replace').decode('latin-1')
        pdf.multi_cell(epw, 5, safe_line)

    pdf.output(str(pdf_path))
    print(f"Generated: {pdf_path}")


def main():
    base = Path(__file__).parent

    # Generate PDF resumes
    text_to_pdf(base / "sample_resume_1.txt", base / "sample_resume_1.pdf")
    text_to_pdf(base / "sample_resume_2.txt", base / "sample_resume_2.pdf")

    print("Done! PDF resumes created.")


if __name__ == "__main__":
    main()