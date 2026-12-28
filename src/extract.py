"""Extract the handbook page by page, so every training pair keeps a page number.

    python src/extract.py

Writes data/pages.jsonl with one record per page: {"page": 1-based, "text": ...}.
Page numbers match what the RAG arm reports (main.py adds 1 to PyPDF's 0-based index),
so an arm's cited page can be compared against the eval set's gold_pages directly.
"""
import json
import pathlib
import re

from pypdf import PdfReader

ROOT = pathlib.Path(__file__).resolve().parent.parent
PDF = ROOT / "data" / "handbook.pdf"
OUT = ROOT / "data" / "pages.jsonl"


def numeric_share(text: str) -> float:
    """Share of tokens that are pure numbers or punctuation. Pages 19-24 of this handbook are a
    chemical exposure-limits table whose column alignment the PDF text layer does not preserve,
    so a generator reading them invents relationships between numbers that are not really adjacent.
    Measured, not guessed: those six pages score 47-71% here and every other page scores 25% or less."""
    tokens = text.split()
    if not tokens:
        return 1.0
    return sum(1 for w in tokens if re.fullmatch(r"[-\d.,%()/]+", w)) / len(tokens)


def clean(text: str) -> str:
    """The PDF's text layer splits words at the line wrap ('Saf ety', 'ha ve') and doubles spaces."""
    text = text.replace("\u00ad", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def main() -> None:
    reader = PdfReader(str(PDF))
    kept = 0
    with OUT.open("w") as f:
        for i, page in enumerate(reader.pages):
            text = clean(page.extract_text() or "")
            if len(text) < 400:          # title page and near-blank front matter carry no answerable fact
                continue
            f.write(json.dumps({"page": i + 1, "chars": len(text),
                                "numeric_share": round(numeric_share(text), 4), "text": text}) + "\n")
            kept += 1
    print(f"pages extracted: {kept}/{len(reader.pages)} -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
