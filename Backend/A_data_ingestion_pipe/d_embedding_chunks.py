import json
import os
import sys
import time
from tqdm import tqdm
from dotenv import load_dotenv

from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

_BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _BACKEND_DIR not in sys.path:
    sys.path.append(_BACKEND_DIR)

from A_data_ingestion_pipe.c_adding_metadata import build_doc_id, clean_meta

# ==============================
# CONFIG
# ==============================

INPUT_FILE = os.path.join(_BACKEND_DIR, "chunks_with_metadata.jsonl")
COLLECTION_NAME = "regulatory_rag"
BATCH_SIZE = 8

# ==============================
# LOAD ENV VARIABLES
# ==============================

load_dotenv()


class _LocalEmbeddings:
    """Fallback embedding wrapper using cached local SentenceTransformer."""

    def __init__(self, model_name="intfloat/e5-small-v2"):
        from sentence_transformers import SentenceTransformer
        self._model = SentenceTransformer(model_name, device="cpu", local_files_only=True)

    def embed_query(self, text):
        return self._model.encode(f"query: {text}", normalize_embeddings=True).tolist()

    def embed_documents(self, texts):
        prefixed = [f"passage: {t}" for t in texts]
        return self._model.encode(prefixed, normalize_embeddings=True).tolist()


def get_embedding_model():
    """Return NVIDIAEmbeddings if NVIDIA_API_KEY is set, else local SentenceTransformer."""
    api_key = os.getenv("NVIDIA_API_KEY", "").strip()
    if api_key:
        return NVIDIAEmbeddings(
            model="nvidia/nv-embed-v1",
            api_key=api_key,
            truncate="NONE"
        )
    print("⚠️  NVIDIA_API_KEY not set — using local intfloat/e5-small-v2 embeddings")
    return _LocalEmbeddings()


def get_qdrant_client():
    """Return remote/server QdrantClient if QDRANT_URL is set, else local disk Qdrant."""
    qdrant_url = os.getenv("QDRANT_URL", "").strip()
    if qdrant_url:
        return QdrantClient(
            url=qdrant_url,
            api_key=os.getenv("QDRANT_API_KEY"),
            timeout=120
        )
    local_path = os.path.join(_BACKEND_DIR, "qdrant_local_db")
    print(f"⚠️  QDRANT_URL not set — using local Qdrant at {local_path}")
    return QdrantClient(path=local_path)


def run_embedding():
    model = get_embedding_model()

    test_vec = model.embed_query("dimension test")
    VECTOR_DIM = len(test_vec)
    print(f"✅ Detected embedding dimension: {VECTOR_DIM}")

    client = get_qdrant_client()

    # Safe recreate collection
    if client.collection_exists(COLLECTION_NAME):
        print("⚠️ Collection exists — deleting")
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=VECTOR_DIM,
            distance=Distance.COSINE
        )
    )

    print("✅ Collection created")

    batch_texts = []
    batch_payloads = []
    id_counter = 0

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Embedding Chunks"):
            chunk = json.loads(line)
            text = chunk.get("text", "")
            if not text.strip():
                continue

            regulation = clean_meta(chunk.get("regulation"))
            source_file = clean_meta(chunk.get("source_file"))
            page = chunk.get("page", -1)
            clause_number = clean_meta(chunk.get("clause_number"))
            doc_id = clean_meta(chunk.get("doc_id"))
            if doc_id == "N/A":
                doc_id = build_doc_id(regulation, source_file, clause_number, page)

            batch_texts.append(text)
            batch_payloads.append({
                "text": text,
                "regulation": regulation,
                "source_file": source_file,
                "page": page,
                "clause_number": clause_number,
                "topic": clean_meta(chunk.get("topic"), "GENERAL"),
                "regulation_type": clean_meta(chunk.get("regulation_type"), "GENERAL"),
                "doc_id": doc_id,
            })

            if len(batch_texts) == BATCH_SIZE:
                embeddings = model.embed_documents(batch_texts)
                points = [
                    PointStruct(
                        id=id_counter + i,
                        vector=embeddings[i],
                        payload=batch_payloads[i]
                    )
                    for i in range(len(embeddings))
                ]

                for attempt in range(3):
                    try:
                        client.upsert(
                            collection_name=COLLECTION_NAME,
                            points=points
                        )
                        break
                    except Exception:
                        print(f"⚠️ Upload failed, retry {attempt+1}/3")
                        time.sleep(3)

                id_counter += len(points)
                batch_texts = []
                batch_payloads = []

    if batch_texts:
        embeddings = model.embed_documents(batch_texts)
        points = [
            PointStruct(
                id=id_counter + i,
                vector=embeddings[i],
                payload=batch_payloads[i]
            )
            for i in range(len(embeddings))
        ]
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points
        )

    client.close()
    print("🚀 Embedding + Vector DB Insertion Complete")


if __name__ == "__main__":
    run_embedding()