from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path

import chromadb
import numpy as np
import streamlit as st

from healthcare_rag_config import CHROMA_DB_DIR, EMBEDDING_MODEL_NAME


BATCH_SIZE = 500
NORMALIZED_VECTOR_TOLERANCE = 1e-3

st.set_page_config(
    page_title="ChromaDB Dashboard",
    page_icon=":bar_chart:",
    layout="wide",
)


def directory_size(path: Path) -> int:
    return sum(
        file.stat().st_size
        for file in path.rglob("*")
        if file.is_file()
    )


def format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TB"


def get_sample_embedding(collection: chromadb.Collection) -> tuple[str, int | None]:
    sample = collection.get(limit=1, include=["embeddings", "metadatas"])
    embedding_model = "Not recorded"
    metadatas = sample["metadatas"] or []
    if metadatas and metadatas[0]:
        embedding_model = str(metadatas[0].get("embedding_model", embedding_model))

    embeddings = sample["embeddings"]
    dimension = (
        int(embeddings.shape[1])
        if embeddings is not None and len(embeddings) > 0
        else None
    )
    return embedding_model, dimension


@st.cache_data(show_spinner=False)
def load_inventory(store_path: str) -> dict[str, object]:
    path = Path(store_path)
    client = chromadb.PersistentClient(path=store_path)
    collections = sorted(client.list_collections(), key=lambda item: item.name)
    rows: list[dict[str, object]] = []
    for collection in collections:
        embedding_model, dimension = get_sample_embedding(collection)
        metadata = collection.metadata or {}
        configuration = collection.configuration or {}
        hnsw_configuration = configuration.get("hnsw") or {}
        rows.append(
            {
                "Collection": collection.name,
                "ID": str(collection.id),
                "Records": collection.count(),
                "Embedding model": embedding_model,
                "Dimensions": dimension,
                "Distance metric": metadata.get(
                    "hnsw:space",
                    hnsw_configuration.get("space", "Not recorded"),
                ),
            }
        )

    return {
        "tenant": client.tenant,
        "database": client.database,
        "collections": rows,
        "collection_names": [collection.name for collection in collections],
        "record_count": sum(collection.count() for collection in collections),
        "store_size": directory_size(path),
        "refreshed_at": datetime.now().astimezone().strftime(
            "%Y-%m-%d %H:%M:%S %Z"
        ),
    }


@st.cache_data(show_spinner=False)
def load_record_ids(store_path: str, collection_name: str) -> list[str]:
    client = chromadb.PersistentClient(path=store_path)
    collection = client.get_collection(name=collection_name)
    return sorted(collection.get(include=[])["ids"])


@st.cache_data(show_spinner=False)
def calculate_embedding_stats(
    store_path: str,
    collection_name: str,
    expected_model: str,
) -> dict[str, object]:
    client = chromadb.PersistentClient(path=store_path)
    collection = client.get_collection(name=collection_name)
    record_count = collection.count()

    dimensions: set[int] = set()
    missing_documents = 0
    missing_embeddings = 0
    missing_model_metadata = 0
    mismatched_model_metadata = 0
    non_finite_vectors = 0
    zero_vectors = 0
    non_unit_vectors = 0
    vector_count = 0
    norm_sum = 0.0
    norm_squared_sum = 0.0
    norm_min = math.inf
    norm_max = -math.inf
    component_count = 0
    component_sum = 0.0
    component_squared_sum = 0.0
    component_min = math.inf
    component_max = -math.inf

    for offset in range(0, record_count, BATCH_SIZE):
        batch = collection.get(
            limit=min(BATCH_SIZE, record_count - offset),
            offset=offset,
            include=["documents", "embeddings", "metadatas"],
        )
        ids = batch["ids"]
        documents = batch["documents"] or []
        metadatas = batch["metadatas"] or []
        embeddings = batch["embeddings"]

        missing_documents += sum(
            index >= len(documents)
            or documents[index] is None
            or not str(documents[index]).strip()
            for index in range(len(ids))
        )
        for index in range(len(ids)):
            metadata = metadatas[index] if index < len(metadatas) else None
            model_name = (metadata or {}).get("embedding_model")
            if not model_name:
                missing_model_metadata += 1
            elif model_name != expected_model:
                mismatched_model_metadata += 1

        if embeddings is None:
            missing_embeddings += len(ids)
            continue

        vectors = np.asarray(embeddings, dtype=np.float64)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        if vectors.ndim != 2:
            missing_embeddings += len(ids)
            continue

        dimensions.add(int(vectors.shape[1]))
        missing_embeddings += max(0, len(ids) - vectors.shape[0])
        finite_components = vectors[np.isfinite(vectors)]
        if finite_components.size:
            component_count += int(finite_components.size)
            component_sum += float(finite_components.sum())
            component_squared_sum += float(np.square(finite_components).sum())
            component_min = min(component_min, float(finite_components.min()))
            component_max = max(component_max, float(finite_components.max()))

        finite_rows = np.isfinite(vectors).all(axis=1)
        non_finite_vectors += int((~finite_rows).sum())
        valid_vectors = vectors[finite_rows]
        if not valid_vectors.size:
            continue

        norms = np.linalg.norm(valid_vectors, axis=1)
        vector_count += int(norms.size)
        norm_sum += float(norms.sum())
        norm_squared_sum += float(np.square(norms).sum())
        norm_min = min(norm_min, float(norms.min()))
        norm_max = max(norm_max, float(norms.max()))
        zero_vectors += int((norms <= 1e-12).sum())
        non_unit_vectors += int(
            (np.abs(norms - 1.0) > NORMALIZED_VECTOR_TOLERANCE).sum()
        )

    norm_mean = norm_sum / vector_count if vector_count else None
    norm_variance = (
        max(norm_squared_sum / vector_count - norm_mean**2, 0.0)
        if vector_count and norm_mean is not None
        else None
    )
    component_mean = component_sum / component_count if component_count else None
    component_variance = (
        max(component_squared_sum / component_count - component_mean**2, 0.0)
        if component_count and component_mean is not None
        else None
    )

    return {
        "record_count": record_count,
        "vector_count": vector_count,
        "dimensions": sorted(dimensions),
        "missing_documents": missing_documents,
        "missing_embeddings": missing_embeddings,
        "missing_model_metadata": missing_model_metadata,
        "mismatched_model_metadata": mismatched_model_metadata,
        "non_finite_vectors": non_finite_vectors,
        "zero_vectors": zero_vectors,
        "non_unit_vectors": non_unit_vectors,
        "norm_min": norm_min if vector_count else None,
        "norm_mean": norm_mean,
        "norm_std": math.sqrt(norm_variance) if norm_variance is not None else None,
        "norm_max": norm_max if vector_count else None,
        "component_count": component_count,
        "component_min": component_min if component_count else None,
        "component_mean": component_mean,
        "component_std": (
            math.sqrt(component_variance) if component_variance is not None else None
        ),
        "component_max": component_max if component_count else None,
    }


def show_metric(label: str, value: object) -> None:
    st.metric(label, value if value is not None else "N/A")


st.title("ChromaDB Monitoring Dashboard")
st.caption("Read-only monitoring for the configured local Chroma persistent store.")

if not CHROMA_DB_DIR.is_dir():
    st.error(f"Configured Chroma store was not found: {CHROMA_DB_DIR}")
    st.stop()

if st.sidebar.button("Refresh metrics"):
    st.cache_data.clear()
    st.rerun()

try:
    inventory = load_inventory(str(CHROMA_DB_DIR))
except (OSError, RuntimeError, ValueError) as error:
    st.error(f"Could not read the configured Chroma store: {error}")
    st.stop()

st.sidebar.caption(f"Store path: `{CHROMA_DB_DIR}`")
st.sidebar.caption(f"Last refreshed: {inventory['refreshed_at']}")

overview_columns = st.columns(4)
with overview_columns[0]:
    show_metric("Tenant", inventory["tenant"])
with overview_columns[1]:
    show_metric("Active database", inventory["database"])
with overview_columns[2]:
    show_metric("Collections", len(inventory["collection_names"]))
with overview_columns[3]:
    show_metric("Total records", inventory["record_count"])

st.caption(
    "Collection inventory covers the active tenant/database visible through this "
    "configured persistent store."
)
st.metric("Persistent store size", format_bytes(int(inventory["store_size"])))
st.subheader("Collections")
if inventory["collections"]:
    st.dataframe(
        inventory["collections"],
        hide_index=True,
        width="stretch",
    )
    selected_collection = st.selectbox(
        "Inspect collection",
        inventory["collection_names"],
    )
    client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
    collection = client.get_collection(name=selected_collection)
    st.subheader(f"Collection details: {selected_collection}")
    details_columns = st.columns(3)
    with details_columns[0]:
        show_metric("Collection ID", str(collection.id))
    with details_columns[1]:
        show_metric("Record count", collection.count())
    with details_columns[2]:
        show_metric("Expected embedding model", EMBEDDING_MODEL_NAME)

    st.markdown("#### Collection metadata")
    st.json(collection.metadata or {})
    configuration = collection.configuration or {}
    st.markdown("#### HNSW index configuration")
    st.json(configuration.get("hnsw") or {})

    st.markdown("#### Inspect embedding by ID")
    try:
        record_ids = load_record_ids(str(CHROMA_DB_DIR), selected_collection)
    except (OSError, RuntimeError, ValueError) as error:
        st.error(f"Could not load record IDs: {error}")
        st.stop()

    if record_ids:
        selected_record_id = st.selectbox("Select chunk (ID)", record_ids)
        selected_record = collection.get(
            ids=[selected_record_id],
            include=["documents", "embeddings", "metadatas"],
        )
        selected_embeddings = selected_record["embeddings"]
        if selected_embeddings is None or len(selected_embeddings) == 0:
            st.warning(f"No embedding is stored for record `{selected_record_id}`.")
        else:
            vector = np.asarray(selected_embeddings[0], dtype=np.float64)
            formatted_vector = ",\n ".join(
                ", ".join(
                    f"{value:.9g}" for value in vector[start : start + 8]
                )
                for start in range(0, vector.size, 8)
            )
            st.markdown(
                f"**Complete embedding vector** for `{selected_record_id}` "
                f"({vector.size} dimensions)"
            )
            st.code(f"[{formatted_vector}]", language="text")

        documents = selected_record["documents"] or []
        if documents and documents[0] is not None:
            with st.expander("Selected record document"):
                st.write(documents[0])
        metadatas = selected_record["metadatas"] or []
        with st.expander("Selected record metadata"):
            st.json(metadatas[0] if metadatas and metadatas[0] else {})
    else:
        st.info("The selected collection has no records to inspect.")

    with st.spinner("Scanning stored embeddings for statistics..."):
        try:
            stats = calculate_embedding_stats(
                str(CHROMA_DB_DIR),
                selected_collection,
                EMBEDDING_MODEL_NAME,
            )
        except (OSError, RuntimeError, ValueError) as error:
            st.error(f"Could not calculate embedding statistics: {error}")
            st.stop()

    st.subheader("Embedding statistics")
    stat_columns = st.columns(4)
    with stat_columns[0]:
        show_metric("Vectors scanned", stats["vector_count"])
    with stat_columns[1]:
        show_metric(
            "Vector dimensions",
            ", ".join(str(value) for value in stats["dimensions"]) or "N/A",
        )
    with stat_columns[2]:
        show_metric("Missing embeddings", stats["missing_embeddings"])
    with stat_columns[3]:
        show_metric("Missing documents", stats["missing_documents"])

    st.markdown("#### Vector norm distribution")
    norm_columns = st.columns(4)
    with norm_columns[0]:
        show_metric("Minimum norm", stats["norm_min"])
    with norm_columns[1]:
        show_metric("Mean norm", stats["norm_mean"])
    with norm_columns[2]:
        show_metric("Norm standard deviation", stats["norm_std"])
    with norm_columns[3]:
        show_metric("Maximum norm", stats["norm_max"])

    st.markdown("#### Embedding component distribution")
    component_columns = st.columns(4)
    with component_columns[0]:
        show_metric("Minimum value", stats["component_min"])
    with component_columns[1]:
        show_metric("Mean value", stats["component_mean"])
    with component_columns[2]:
        show_metric("Value standard deviation", stats["component_std"])
    with component_columns[3]:
        show_metric("Maximum value", stats["component_max"])

    integrity_columns = st.columns(4)
    with integrity_columns[0]:
        show_metric("Zero-norm vectors", stats["zero_vectors"])
    with integrity_columns[1]:
        show_metric("Non-unit vectors", stats["non_unit_vectors"])
    with integrity_columns[2]:
        show_metric("Non-finite vectors", stats["non_finite_vectors"])
    with integrity_columns[3]:
        show_metric(
            "Missing / mismatched model tags",
            (
                f"{stats['missing_model_metadata']} / "
                f"{stats['mismatched_model_metadata']}"
            ),
        )
    st.caption(
        "Statistics scan the selected collection in batches. Unit vectors are "
        f"defined as norms within ±{NORMALIZED_VECTOR_TOLERANCE:g} of 1."
    )
else:
    st.info("No collections were found in the configured Chroma database.")
