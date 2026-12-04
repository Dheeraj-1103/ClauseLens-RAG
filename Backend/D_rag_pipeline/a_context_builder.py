import os
import sys

_BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _BACKEND_DIR not in sys.path:
    sys.path.append(_BACKEND_DIR)

from A_data_ingestion_pipe.c_adding_metadata import clean_meta


def build_context(chunks):
    """
    Build a formatted context string from retrieved chunks.

    Each chunk dict can come from two places:
      - hybrid_search  → keys: text, regulation, clause, page, doc_id
      - reranker       → returns original Qdrant payload dicts
                          keys: text, regulation, clause_number, page, doc_id

    We handle both key names gracefully so context is never empty.
    """
    context = ""

    for i, ch in enumerate(chunks):
        # Support both 'clause' (hybrid_search output) and 'clause_number' (raw payload)
        clause = clean_meta(ch.get("clause"))
        if clause == "N/A":
            clause = clean_meta(ch.get("clause_number"))
        page       = ch.get("page") if ch.get("page") not in (None, -1, "") else "N/A"
        regulation = clean_meta(ch.get("regulation"))
        source     = clean_meta(ch.get("source_file"))
        if source == "N/A":
            source = clean_meta(ch.get("doc_id"))
        topic      = clean_meta(ch.get("topic"))
        text       = ch.get("text", "")

        context += f"""
[Document {i+1}]
Regulation : {regulation}
Document   : {source}
Topic      : {topic}
Clause     : {clause}
Page       : {page}
Text:
{text}
"""
    return context