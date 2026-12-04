import sys
import os
import json

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from A_data_ingestion_pipe.c_adding_metadata import build_doc_id, clean_meta
from B_query_retrieval.b_hybrid_search import hybrid_search
from C_query_reranking.a_cross_encoding import rerank
from D_rag_pipeline.a_context_builder import build_context
from D_rag_pipeline.b_prompt_template import build_prompt
from D_rag_pipeline.c_llm_client import generate_answer, stream_answer


def _build_sources(context_chunks):
    """Extract structured citation objects from retrieved chunks."""
    sources = []
    seen = set()

    for c in context_chunks:
        clause = clean_meta(c.get("clause"))
        if clause == "N/A":
            clause = clean_meta(c.get("clause_number"))
        page        = c.get("page") if c.get("page") not in (None, -1, "") else "N/A"
        regulation  = clean_meta(c.get("regulation"))
        source_file = clean_meta(c.get("source_file"))
        topic       = clean_meta(c.get("topic"), "GENERAL")
        doc_id      = clean_meta(c.get("doc_id"))
        if doc_id == "N/A" or "UNKNOWN" in doc_id.upper():
            doc_id = build_doc_id(regulation, source_file, clause, page)

        dedup_key = (doc_id, page)
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        sources.append({
            "doc_id":      doc_id,
            "regulation":  regulation,
            "source_file": source_file,
            "clause":      clause,
            "page":        page,
            "topic":       topic,
        })

    return sources


class RAGPipeline:

    # ── Blocking path (useful for CLI testing) ─────────────────────────────
    def run(self, query):

        results = hybrid_search(query, top_k=30) or []
        if not results:
            return {"answer": "No regulatory chunks retrieved.", "sources": []}

        top_chunks = rerank(query, results) or results
        context_chunks = top_chunks[:5]

        context = build_context(context_chunks)
        prompt  = build_prompt(query, context)
        answer  = generate_answer(prompt)
        sources = _build_sources(context_chunks)

        return {"answer": answer, "sources": sources}

    # ── True streaming path (used by /ask-stream) ──────────────────────────
    def run_stream(self, query):
        """
        Generator that:
          1. Runs retrieval + reranking synchronously (~1-2 s)
          2. Immediately yields LLM tokens as they arrive from the model
          3. Finishes with the sentinel: \\n__SOURCES__:<json>

        Frontend protocol:
          • All text before the sentinel  → answer content
          • JSON after the sentinel       → structured source citations
        """

        print("\n🔥 STREAM QUERY:", query)

        # ── Retrieval ──────────────────────────────────────────────────────
        results = hybrid_search(query, top_k=30) or []

        if not results:
            yield "No regulatory chunks retrieved."
            yield "\n__SOURCES__:[]"
            return

        # ── Rerank ─────────────────────────────────────────────────────────
        top_chunks = rerank(query, results) or results
        context_chunks = top_chunks[:5]

        # ── Context + Prompt ───────────────────────────────────────────────
        context = build_context(context_chunks)
        prompt  = build_prompt(query, context)

        # ── Stream LLM tokens in real-time ─────────────────────────────────
        print("🚀 Streaming LLM response...")
        for token in stream_answer(prompt):
            yield token

        # ── Sources sentinel ───────────────────────────────────────────────
        sources = _build_sources(context_chunks)
        yield f"\n__SOURCES__:{json.dumps(sources, ensure_ascii=False)}"

        print("✅ STREAM COMPLETE\n")


def rag_answer(query):
    """Convenience wrapper used by clirunner.py."""
    return RAGPipeline().run(query)