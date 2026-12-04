import numpy as np
from rank_bm25 import BM25Okapi
from functools import lru_cache
from tqdm import tqdm
import time
from dotenv import load_dotenv
import os
import sys

_BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _BACKEND_DIR not in sys.path:
    sys.path.append(_BACKEND_DIR)

from A_data_ingestion_pipe.c_adding_metadata import (
    build_doc_id,
    clean_meta,
    extract_clause_number,
)
from A_data_ingestion_pipe.d_embedding_chunks import (
    get_embedding_model,
    get_qdrant_client,
)

load_dotenv()

COLLECTION_NAME = "regulatory_rag"

# ── Qdrant client (lightweight — no network call on init) ────────────────────
print("🔵 Connecting Qdrant...")
client = get_qdrant_client()

# ── Load BM25 corpus at startup (fast — just Qdrant scroll, no ML model) ────
print("🔵 Loading corpus from Qdrant...")

corpus       = []
id_to_payload = {}
id_list      = []

scroll_offset = None
total = 0

if client.collection_exists(COLLECTION_NAME):
    while True:
        points, scroll_offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=500,
            offset=scroll_offset
        )

        for p in tqdm(points, desc="Loading batch"):
            text = p.payload.get("text")
            if not text:
                continue
            corpus.append(text.split())
            id_to_payload[p.id] = p.payload
            id_list.append(p.id)

        total += len(points)
        if scroll_offset is None:
            break

print(f"✅ Loaded {total} chunks")

print("🔵 Building BM25 index...")
bm25 = BM25Okapi(corpus) if corpus else BM25Okapi([["placeholder"]])
print("✅ BM25 ready")

# ── Embedding model — initialised LAZILY on first query ──────────────────────
# NVIDIAEmbeddings makes a network validation call on __init__, which can take
# 30-60s. Deferring it avoids blocking the entire server startup.
_embed_model = None

def _get_embed_model():
    global _embed_model
    if _embed_model is None:
        print("🔵 Loading embedding model (first query)...")
        _embed_model = get_embedding_model()
        print("✅ Embedding model ready")
    return _embed_model


@lru_cache(maxsize=256)
def _embed_cached(query: str):
    return tuple(_get_embed_model().embed_query(query))


def hybrid_search(query, top_k=30):

    print("\n🔎 Embedding query...")
    start_time = time.time()

    # ── Dense (vector) search ──────────────────────────────────────────────
    vec = list(_embed_cached(query))

    dense_results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=vec,
        limit=top_k
    )
    dense_hits = [r.payload for r in dense_results.points]

    # ── Sparse (BM25) search ───────────────────────────────────────────────
    scores   = bm25.get_scores(query.lower().split())
    top_idx  = np.argsort(scores)[::-1][:top_k]
    bm25_hits = [id_to_payload[id_list[i]] for i in top_idx if i < len(id_list)]

    # ── RRF fusion ─────────────────────────────────────────────────────────
    score_map = {}
    for r, d in enumerate(dense_hits):
        t = d.get("text") or ""
        score_map[t] = score_map.get(t, 0) + 1 / (60 + r)
    for r, d in enumerate(bm25_hits):
        t = d.get("text") or ""
        score_map[t] = score_map.get(t, 0) + 1 / (60 + r)

    fused = sorted(score_map.items(), key=lambda x: x[1], reverse=True)
    text_to_payload = {d.get("text", ""): d for d in dense_hits + bm25_hits}

    ranked = [(t, s) for t, s in fused if t in text_to_payload][:top_k]

    end_time = time.time()
    print(f"⚡ Retrieval completed in {end_time - start_time:.2f} sec")

    results = []
    for rank, (text, score) in enumerate(ranked):
        payload = text_to_payload[text]

        regulation  = clean_meta(payload.get("regulation"))
        source_file = clean_meta(payload.get("source_file"))
        page        = payload.get("page") if payload.get("page") not in (None, -1, "") else "N/A"
        clause      = clean_meta(payload.get("clause_number"))
        if clause == "N/A":
            clause = extract_clause_number(text) or "N/A"
        topic       = clean_meta(payload.get("topic"), "GENERAL")
        reg_type    = clean_meta(payload.get("regulation_type"), "GENERAL")
        doc_id      = clean_meta(payload.get("doc_id"))
        if doc_id == "N/A" or "UNKNOWN" in doc_id.upper():
            doc_id = build_doc_id(regulation, source_file, clause, page)

        # Debug print
        print(f"\n--- Rank {rank+1} | Score {score:.4f}")
        print(f"Regulation : {regulation}")
        print(f"Source     : {source_file}")
        print(f"Clause     : {clause}")
        print(f"Page       : {page}")

        results.append({
            "id":              doc_id,
            "score":           score,
            "text":            text,
            "regulation":      regulation,
            "source_file":     source_file,
            "clause":          clause,
            "clause_number":   clause,
            "topic":           topic,
            "page":            page,
            "regulation_type": reg_type,
            "doc_id":          doc_id,
        })

    return results