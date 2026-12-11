from __future__ import annotations

import json

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer

from healthcare_rag_config import (
    APP_DIR,
    CHROMA_DB_DIR,
    COLLECTION_NAME,
    EMBEDDING_DIMENSION,
    EMBEDDING_MODEL_NAME,
)
from sentence_transformers.util import truncate_embeddings


DATA_FILE = APP_DIR / "healthcaredata.json"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120


def split_into_chunks(text: str) -> list[str]:
    chunks: list[str] = []
    for paragraph in (line.strip() for line in text.splitlines()):
        if not paragraph:
            continue

        start = 0
        while len(paragraph) - start > CHUNK_SIZE:
            end = paragraph.rfind(" ", start, start + CHUNK_SIZE)
            if end <= start:
                end = start + CHUNK_SIZE
            chunks.append(paragraph[start:end].strip())
            start = max(end - CHUNK_OVERLAP, start + 1)

        remainder = paragraph[start:].strip()
        if remainder:
            chunks.append(remainder)

    return chunks


def load_chunks() -> list[str]:
    if not DATA_FILE.is_file():
        raise FileNotFoundError(f"Data file was not found: {DATA_FILE}")

    payload = json.loads(DATA_FILE.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError("JSON root must be an object with a 'documents' array.")

    records = payload.get("documents")
    if not isinstance(records, list) or not records:
        raise ValueError("JSON must contain a non-empty 'documents' array.")

    chunks: list[str] = []
    for index, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise ValueError(f"Document record {index} must be an object.")
        text = record.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Document record {index} must have non-empty text.")
        chunks.extend(split_into_chunks(text.strip()))

    if not chunks:
        raise ValueError(f"No text to index in {DATA_FILE.name}.")
    return chunks


def sync_collection(collection: chromadb.Collection, chunks: list[str]) -> bool:
    chunk_ids = [f"chunk-{index}" for index in range(len(chunks))]
    stored = collection.get(include=["documents", "metadatas"])
    stored_ids = stored["ids"]
    stored_documents = stored["documents"] or []
    stored_metadatas = stored["metadatas"] or []
    expected_by_id = dict(zip(chunk_ids, chunks))
    stored_by_id = dict(zip(stored_ids, stored_documents))
    stored_models_by_id = {
        chunk_id: (metadata or {}).get("embedding_model")
        for chunk_id, metadata in zip(stored_ids, stored_metadatas)
    }
    stored_dimensions_by_id = {
        chunk_id: (metadata or {}).get("embedding_dimension")
        for chunk_id, metadata in zip(stored_ids, stored_metadatas)
    }
    expected_models_by_id = {
        chunk_id: EMBEDDING_MODEL_NAME for chunk_id in chunk_ids
    }
    expected_dimensions_by_id = {
        chunk_id: EMBEDDING_DIMENSION for chunk_id in chunk_ids
    }

    if stored_ids:
        stored_embeddings = collection.get(
            limit=1,
            include=["embeddings"],
        )["embeddings"]
        if stored_embeddings is None or len(stored_embeddings) == 0:
            raise ValueError(
                f"Chroma collection '{COLLECTION_NAME}' has records without vectors."
            )
        stored_dimension = len(stored_embeddings[0])
        if stored_dimension != EMBEDDING_DIMENSION:
            raise ValueError(
                f"Chroma collection '{COLLECTION_NAME}' contains "
                f"{stored_dimension}-dimensional vectors, but the configured "
                f"dimension is {EMBEDDING_DIMENSION}. Use a new collection name."
            )

    if (
        stored_by_id == expected_by_id
        and set(stored_ids) == set(chunk_ids)
        and stored_models_by_id == expected_models_by_id
        and stored_dimensions_by_id == expected_dimensions_by_id
    ):
        print(f"Chroma already contains the current {len(chunks)} chunks.")
        return False

    print(f"Embedding and syncing {len(chunks)} chunks...")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    model_dimension = model.get_embedding_dimension()
    if not 1 <= EMBEDDING_DIMENSION <= model_dimension:
        raise ValueError(
            f"EMBEDDING_DIMENSION must be between 1 and {model_dimension} for "
            f"{EMBEDDING_MODEL_NAME}."
        )
    embeddings = model.encode(
        chunks,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    embeddings = truncate_embeddings(
        np.asarray(embeddings, dtype=np.float32),
        truncate_dim=EMBEDDING_DIMENSION,
    )
    collection.upsert(
        ids=chunk_ids,
        documents=chunks,
        embeddings=embeddings.tolist(),
        metadatas=[
            {
                "embedding_model": EMBEDDING_MODEL_NAME,
                "embedding_dimension": EMBEDDING_DIMENSION,
            }
            for _ in chunks
        ],
    )
    stale_ids = list(set(stored_ids) - set(chunk_ids))
    if stale_ids:
        collection.delete(ids=stale_ids)
    return True


def main() -> None:
    chunks = load_chunks()
    client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={
            "hnsw:space": "cosine",
            "embedding_dimension": EMBEDDING_DIMENSION,
        },
    )
    if (collection.metadata or {}).get("hnsw:space") != "cosine":
        raise ValueError(
            f"Chroma collection '{COLLECTION_NAME}' must use cosine distance."
        )

    sync_collection(collection, chunks)
    print(
        f"Ingestion complete: {collection.count()} chunks in "
        f"'{COLLECTION_NAME}' at {CHROMA_DB_DIR}."
    )


if __name__ == "__main__":
    main()
