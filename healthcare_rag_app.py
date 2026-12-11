from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import streamlit as st
from dotenv import load_dotenv
from openai import APIError, OpenAI
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import truncate_embeddings

from healthcare_rag_config import EMBEDDING_DIMENSION


APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
DATA_FILE = APP_DIR / "healthcaredata.json"
load_dotenv(APP_DIR / ".env")
load_dotenv(PROJECT_ROOT / ".env")

EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
).strip()
GROQ_MODEL_NAME = os.getenv("GROQ_MODEL", "").strip()
DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120

st.set_page_config(page_title="Healthcare RAG", page_icon=":hospital:", layout="wide")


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


@st.cache_resource(show_spinner="Loading the embedding model and indexing the file...")
def load_index(
    embedding_dimension: int,
) -> tuple[SentenceTransformer, list[str], np.ndarray]:
    if not DATA_FILE.is_file():
        raise FileNotFoundError(f"Data file was not found: {DATA_FILE}")

    payload = json.loads(DATA_FILE.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError("JSON root must be an object with a 'documents' array.")

    records = payload.get("documents")
    if not isinstance(records, list) or not records:
        raise ValueError("JSON must contain a non-empty 'documents' array.")

    document_texts: list[str] = []
    for index, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise ValueError(f"Document record {index} must be an object.")
        text = record.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Document record {index} must have non-empty text.")
        document_texts.append(text.strip())

    chunks = [
        chunk
        for document_text in document_texts
        for chunk in split_into_chunks(document_text)
    ]
    if not chunks:
        raise ValueError(f"No text to index in {DATA_FILE.name}.")

    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    model_dimension = model.get_embedding_dimension()
    if not 1 <= embedding_dimension <= model_dimension:
        raise ValueError(
            f"EMBEDDING_DIMENSION must be between 1 and {model_dimension} for "
            f"{EMBEDDING_MODEL_NAME}."
        )
    embeddings = model.encode(
        chunks,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    embeddings = truncate_embeddings(
        np.asarray(embeddings, dtype=np.float32),
        truncate_dim=embedding_dimension,
    )
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("The embedding model produced a zero-length document vector.")
    embeddings = embeddings / norms
    return model, chunks, embeddings


def retrieve(
    question: str,
    model: SentenceTransformer,
    chunks: list[str],
    embeddings: np.ndarray,
    embedding_dimension: int,
) -> tuple[list[tuple[str, float]], np.ndarray, list[np.ndarray]]:
    query_embedding = model.encode(
        question,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    query_embedding = np.asarray(
        truncate_embeddings(
            np.asarray(query_embedding, dtype=np.float32),
            truncate_dim=embedding_dimension,
        ),
        dtype=np.float32,
    )
    query_norm = np.linalg.norm(query_embedding)
    if query_norm <= 1e-12:
        raise ValueError("The embedding model produced a zero-length query vector.")
    query_embedding = query_embedding / query_norm
    # Both truncated vectors are normalized, so their dot product is cosine similarity.
    scores = embeddings @ query_embedding
    top_indices = np.argsort(scores)[::-1][: min(3, len(chunks))]
    ranked_indices = [int(index) for index in top_indices]
    matches = [
        (chunks[index], float(scores[index]))
        for index in ranked_indices
    ]
    match_embeddings = [embeddings[index].copy() for index in ranked_indices]
    return matches, query_embedding, match_embeddings


def format_embedding_vector(vector: list[float] | np.ndarray) -> str:
    values = np.asarray(vector, dtype=np.float32).reshape(-1)
    lines = [
        ", ".join(f"{value:.9g}" for value in values[start : start + 8])
        for start in range(0, values.size, 8)
    ]
    return "[\n " + ",\n ".join(lines) + "\n]"

#123
def generate_answer(question: str, matches: list[tuple[str, float]]) -> str:
    api_key = os.getenv("GROQ_API_KEY")
    model_name = GROQ_MODEL_NAME
    base_url = os.getenv("GROQ_BASE_URL", DEFAULT_GROQ_BASE_URL)
    missing_settings = [
        name
        for name, value in (("GROQ_API_KEY", api_key), ("GROQ_MODEL", model_name))
        if not value
    ]
    if missing_settings:
        raise ValueError(
            "Set the following values in the workspace .env file to enable the LLM: "
            + ", ".join(missing_settings)
        )

    context = "\n\n".join(
        f"[Source {index}]\n{text}"
        for index, (text, _) in enumerate(matches, start=1)
    )
    client = OpenAI(api_key=api_key, base_url=base_url)
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer the user's question using only the supplied healthcare "
                    "context. If the context does not contain the answer, say so. "
                    "Provide general educational information, not a diagnosis or "
                    "personalized treatment advice."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}",
            },
        ],
        temperature=0.2,
    )
    answer = response.choices[0].message.content
    if not answer:
        raise ValueError("The LLM returned an empty answer.")
    return answer


st.title("Healthcare Knowledge Assistant")
st.caption(
    "Searches healthcaredata.json with sentence-transformer embeddings, "
    "then generates a grounded answer through Groq."
)

try:
    embedding_model, document_chunks, document_embeddings = load_index(
        EMBEDDING_DIMENSION
    )
except (FileNotFoundError, UnicodeDecodeError, ValueError, OSError, RuntimeError) as error:
    st.error(f"Could not load and index the healthcare data: {error}")
    st.stop()

st.sidebar.success(f"Indexed {len(document_chunks)} text chunks in memory.")
st.sidebar.markdown("#### Models")
st.sidebar.caption(f"Embedding model: `{EMBEDDING_MODEL_NAME}`")
st.sidebar.caption(f"Vector dimension: `{EMBEDDING_DIMENSION}`")
st.sidebar.caption(
    f"Groq LLM model: `{GROQ_MODEL_NAME or 'Not configured'}`"
)
st.sidebar.caption(f"Source file: `{DATA_FILE.name}`")

with st.form("question_form"):
    question = st.text_input("Ask a question about the healthcare information")
    submitted = st.form_submit_button("Search and answer")

if submitted:
    if not question.strip():
        st.warning("Enter a question before submitting.")
    else:
        ranked_matches, query_embedding, match_embeddings = retrieve(
            question.strip(),
            embedding_model,
            document_chunks,
            document_embeddings,
            EMBEDDING_DIMENSION,
        )
        try:
            llm_answer = generate_answer(question.strip(), ranked_matches)
            llm_error = None
        except (APIError, ValueError) as error:
            llm_answer = None
            llm_error = str(error)

        st.session_state["rag_result"] = {
            "question": question.strip(),
            "matches": ranked_matches,
            "query_embedding": query_embedding.tolist(),
            "match_embeddings": [
                embedding.tolist() for embedding in match_embeddings
            ],
            "answer": llm_answer,
            "llm_error": llm_error,
        }

result = st.session_state.get("rag_result")
if result:
    query_embedding = result.get("query_embedding")
    if query_embedding is not None:
        st.subheader("Input query embedding vector")
        st.caption(f"{len(query_embedding)} dimensions")
        st.code(format_embedding_vector(query_embedding), language="text")

    st.subheader("Top 3 retrieved matches")
    match_embeddings = result.get("match_embeddings", [])
    for rank, (text, similarity) in enumerate(result["matches"], start=1):
        with st.expander(f"#{rank} · cosine similarity {similarity:.4f}", expanded=True):
            st.write(text)
            if rank <= len(match_embeddings):
                vector = match_embeddings[rank - 1]
                st.markdown(
                    f"**Retrieved chunk embedding vector** "
                    f"({len(vector)} dimensions)"
                )
                st.code(format_embedding_vector(vector), language="text")

    st.subheader("LLM answer")
    if result["answer"]:
        st.markdown(result["answer"])
    else:
        st.error(f"Could not generate an LLM answer: {result['llm_error']}")
