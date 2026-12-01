"""Step 1: extract text with its location from every file in data/uploads."""

import json

import pymupdf
from docx import Document
from docx.table import Table

from common import DATA_DIR, UPLOAD_DIR


def extract_pdf(path):
    with pymupdf.open(path) as pdf:
        return [{"source": path.name, "source_type": "pdf", "page": number, "text": text}
                for number, page in enumerate(pdf, start=1)
                if (text := page.get_text("text").strip())]


def extract_docx(path):
    """Paragraphs and table rows in document order, each with its heading path."""
    records, heading_path, paragraph, table = [], [], 0, 0

    for block in Document(path).iter_inner_content():
        base = {"source": path.name, "source_type": "docx"}

        if isinstance(block, Table):
            table += 1
            for row_number, row in enumerate(block.rows, start=1):
                text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if text:
                    records.append({**base, "table": table, "row": row_number,
                                    "heading_path": heading_path.copy(), "text": text})
            continue

        text = block.text.strip()
        if not text:
            continue
        paragraph += 1
        style = block.style.name if block.style else ""
        if style.startswith("Heading"):
            level = style.removeprefix("Heading").strip()
            heading_path = heading_path[:(int(level) if level.isdigit() else 1) - 1] + [text]
        records.append({**base, "paragraph": paragraph, "heading_path": heading_path.copy(), "text": text})

    return records


def extract_txt(path):
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    return [{"source": path.name, "source_type": "txt", "line": number, "text": line.strip()}
            for number, line in enumerate(lines, start=1) if line.strip()]


EXTRACTORS = {".pdf": extract_pdf, ".docx": extract_docx, ".txt": extract_txt}


def main():
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in UPLOAD_DIR.iterdir() if f.is_file() and f.suffix.lower() in EXTRACTORS)

    if not files:
        print(f"No supported documents found in: {UPLOAD_DIR}")

    for path in files:
        try:
            records = EXTRACTORS[path.suffix.lower()](path)
            output = DATA_DIR / f"{path.stem}.json"
            output.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"SUCCESS: {path.name} | Extracted records: {len(records)} | Saved: {output.name}")
            if not records:
                print(f"WARNING: No extractable text found in {path.name}")
        except Exception as error:
            print(f"FAILED: {path.name} | {type(error).__name__}: {error}")


if __name__ == "__main__":
    main()
