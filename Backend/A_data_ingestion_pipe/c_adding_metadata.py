import json
import re
import os
from tqdm import tqdm

_BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_FILE  = os.path.join(_BACKEND_DIR, "chunks.jsonl")
OUTPUT_FILE = os.path.join(_BACKEND_DIR, "chunks_with_metadata.jsonl")


def extract_clause_number(text):
    """
    Extract clause/section/chapter number from text.
    Handles patterns like:
      5.2.3  →  multi-level decimal
      5.2    →  two-level decimal
      Section 4 / Chapter IV  →  keyword + number or Roman numeral
      (1) / (iv)  →  parenthesised number (anywhere in collapsed text)
      5.     →  standalone numbered clause
    Returns None if no explicit marker is found.
    """

    # Priority 1: multi-level decimal  e.g. 5.2.3 or 5.2 (excluding percentages)
    match = re.search(r'\b(\d+(?:\.\d+){1,})\b(?!\s*%)', text)
    if match:
        return match.group(1)

    # Priority 2: Section / Chapter / Clause / Part keyword + number or Roman numeral
    match = re.search(
        r'(?i:\b(?:section|chapter|clause|article|rule|regulation|part|para(?:graph)?))\s*[-:]?\s*(\d+(?:\.\d+)*|[IVX]{1,6})\b',
        text
    )
    if match:
        return match.group(1)

    # Priority 3: parenthesised number  e.g. (1) or (iv)
    match = re.search(r'(?:^|\s)\((\d{1,3}|[ivx]{1,5})\)(?=\s|$)', text, re.IGNORECASE)
    if match:
        return match.group(1)

    # Priority 4: standalone numbered item  e.g. "4. Some rule"
    match = re.search(r'(?:^|\s)(\d{1,3})\.(?=\s+[A-Z"\'‘“(])', text)
    if match:
        return match.group(1)

    return None


def clean_meta(value, fallback="N/A"):
    """Normalize missing or 'UNKNOWN' metadata values."""
    if value is None:
        return fallback
    text = str(value).strip()
    if not text or text.upper() == "UNKNOWN":
        return fallback
    return text


def build_doc_id(regulation, source_file, clause_number, page="N/A"):
    """Format a clean citation doc_id without 'UNKNOWN'."""
    reg = clean_meta(regulation)
    src = clean_meta(source_file)
    clause = clean_meta(clause_number)
    if clause != "N/A":
        return f"{reg} | {src} | Clause {clause}"
    return f"{reg} | {src} | Page {clean_meta(page)}"


def detect_topic(text):
    """
    Detect legal topic based on keywords
    """

    topic_keywords = {
        "KYC": ["kyc", "customer", "identity", "due diligence"],
        "AML": ["money laundering", "aml", "suspicious", "transaction monitoring"],
        "LENDING": ["loan", "credit", "lending", "borrower"],
        "GOVERNANCE": ["board", "director", "governance", "audit"],
        "CYBERSECURITY": ["cyber", "it risk", "data security"],
        "CAPITAL": ["capital adequacy", "risk weighted", "tier"],
        "LIQUIDITY": ["liquidity", "funding ratio", "lcr"]
    }

    text_lower = text.lower()

    for topic, words in topic_keywords.items():
        for w in words:
            if w in text_lower:
                return topic

    return "GENERAL"


def detect_regulation_type(file_name):
    """
    Tag regulation domain using file name
    """

    name = file_name.lower()

    if "kyc" in name:
        return "KYC"
    elif "nbfc" in name:
        return "NBFC"
    elif "cyber" in name:
        return "IT"
    elif "lending" in name:
        return "LENDING"
    elif "basel" in name:
        return "BASEL"
    else:
        return "GENERAL"


def enrich_chunks():
    new_chunks = []
    last_clause_by_doc = {}

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        for line in tqdm(f):
            chunk = json.loads(line)
            text = chunk.get("text", "")
            if not text.strip():
                continue

            src = chunk.get("source_file") or "N/A"
            reg = chunk.get("regulation") or detect_regulation_type(src)

            clause_number = extract_clause_number(text)
            if clause_number:
                last_clause_by_doc[src] = clause_number
            else:
                clause_number = last_clause_by_doc.get(src) or "N/A"

            topic = detect_topic(text)
            regulation_type = detect_regulation_type(src)

            chunk["clause_number"] = clause_number
            chunk["topic"] = topic
            chunk["regulation_type"] = regulation_type
            # Friendly doc_id used in citations
            chunk["doc_id"] = build_doc_id(reg, src, clause_number, chunk.get("page", "N/A"))

            new_chunks.append(chunk)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for ch in new_chunks:
            f.write(json.dumps(ch) + "\n")

    print("✅ Metadata Enrichment Complete")


if __name__ == "__main__":
    enrich_chunks()