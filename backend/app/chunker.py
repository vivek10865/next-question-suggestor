"""Step 2: group extracted records into ~900-word parents and overlapping ~340-word children."""

import json

from common import CHILD_FILE, DATA_DIR, PARENT_FILE, write_jsonl

# Word counts approximate tokens.
PARENT_MAX_WORDS = 900
CHILD_MAX_WORDS = 340
CHILD_OVERLAP_WORDS = 40
RANGE_KEYS = ("line", "paragraph")  # stored as ranges, not one entry per item


def unique(items):
    out = []
    for item in items:
        if item and item not in out:
            out.append(item)
    return out


def page_span(locations):
    pages = [location["page"] for location in locations if "page" in location]
    return (min(pages), max(pages)) if pages else (None, None)


def compact_locations(locations):
    """Turn consecutive line / paragraph numbers into start-end ranges."""
    compact = [loc for loc in locations if not any(key in loc for key in RANGE_KEYS)]
    for key in RANGE_KEYS:
        for number in sorted({loc[key] for loc in locations if key in loc}):
            if compact and compact[-1].get(f"{key}_end") == number - 1:
                compact[-1][f"{key}_end"] = number
            else:
                compact.append({f"{key}_start": number, f"{key}_end": number})
    return compact


def load_segments(path):
    """Extracted records as segments; records over the parent size are split."""
    records = json.loads(path.read_text(encoding="utf-8"))
    segments = []
    for record in records:
        text = record.get("text", "").strip()
        words = text.split()
        pieces = [text] if len(words) <= PARENT_MAX_WORDS else [
            " ".join(words[i:i + PARENT_MAX_WORDS]) for i in range(0, len(words), PARENT_MAX_WORDS)]
        location = {k: record[k] for k in ("page", "paragraph", "line", "table", "row") if k in record}
        heading = " > ".join(record.get("heading_path") or []) or None
        segments += [{"text": piece, "location": location, "heading": heading} for piece in pieces if piece]
    return records, segments


def create_parents(segments, document_name, source_type, source_name):
    groups, current, count = [], [], 0
    for segment in segments:
        words = len(segment["text"].split())
        if current and count + words > PARENT_MAX_WORDS:
            groups.append(current)
            current, count = [], 0
        current.append(segment)
        count += words
        if count >= PARENT_MAX_WORDS:
            groups.append(current)
            current, count = [], 0
    if current:
        groups.append(current)

    parents = []
    for number, group in enumerate(groups, start=1):
        locations = unique(s["location"] for s in group)
        headings = unique(s["heading"] for s in group)
        page_start, page_end = page_span(locations)
        parents.append({
            "parent_id": f"{document_name}_parent_{number:04d}",
            "source": source_name, "source_type": source_type,
            "page_start": page_start, "page_end": page_end,
            "heading": headings[0] if headings else None, "headings": headings,
            "source_locations": compact_locations(locations),
            "segments": group,
            "text": "\n\n".join(s["text"] for s in group),
            "word_count": sum(len(s["text"].split()) for s in group),
        })
    return parents


def create_children(parent):
    words = [(word, s["location"], s["heading"]) for s in parent["segments"] for word in s["text"].split()]
    step = CHILD_MAX_WORDS - CHILD_OVERLAP_WORDS
    assert step > 0, "CHILD_OVERLAP_WORDS must be smaller than CHILD_MAX_WORDS"

    children = []
    for start in range(0, len(words), step):
        window = words[start:start + CHILD_MAX_WORDS]
        locations = unique(location for _, location, _ in window)
        page_start, page_end = page_span(locations)
        children.append({
            "child_id": f"{parent['parent_id']}_child_{len(children) + 1:03d}",
            "parent_id": parent["parent_id"],
            "source": parent["source"], "source_type": parent["source_type"],
            "page_start": page_start, "page_end": page_end,
            "heading": next((heading for _, _, heading in window if heading), None),
            "source_locations": compact_locations(locations),
            "text": " ".join(word for word, _, _ in window),
            "word_count": len(window),
        })
        if start + CHILD_MAX_WORDS >= len(words):
            break
    return children


def main():
    files = sorted(DATA_DIR.glob("*.json"))
    if not files:
        print(f"No extracted JSON documents found in {DATA_DIR}")
        return

    all_parents, all_children = [], []
    for path in files:
        try:
            records, segments = load_segments(path)
            if not segments:
                print(f"WARNING: No text found in {path.name}")
                continue
            parents = create_parents(segments, path.stem, records[0].get("source_type", "unknown"),
                                     records[0].get("source", path.stem))
            children = [child for parent in parents for child in create_children(parent)]
            all_parents += parents
            all_children += children
            print(f"SUCCESS: {path.name} | Parents: {len(parents)} | Children: {len(children)}")
        except Exception as error:
            print(f"FAILED: {path.name} | {type(error).__name__}: {error}")

    write_jsonl(PARENT_FILE, ({k: v for k, v in p.items() if k != "segments"} for p in all_parents))
    write_jsonl(CHILD_FILE, all_children)
    print(f"\nParents: {len(all_parents)} -> {PARENT_FILE}\nChildren: {len(all_children)} -> {CHILD_FILE}")


if __name__ == "__main__":
    main()
