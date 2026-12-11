from __future__ import annotations

import os

import chromadb
import numpy as np
import streamlit as st
from openai import APIError, OpenAI
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import truncate_embeddings

from healthcare_rag_config import (
    CHROMA_DB_DIR,
    COLLECTION_NAME,
    DEFAULT_GROQ_BASE_URL,
    EMBEDDING_DIMENSION,
    EMBEDDING_MODEL_NAME,
    GROQ_MODEL_NAME,
)


st.set_page_config(
    page_title="Healthcare Chat",
    page_icon=":hospital:",
    layout="wide",
)


@st.cache_resource(show_spinner="Connecting to Chroma and loading the query model...")
def load_retriever(
    embedding_dimension: int,
) -> tuple[SentenceTransformer, chromadb.Collection]:
    if embedding_dimension < 1:
        raise ValueError("EMBEDDING_DIMENSION must be greater than zero.")

    if not CHROMA_DB_DIR.is_dir():
        raise FileNotFoundError(
            f"Chroma store was not found: {CHROMA_DB_DIR}. "
            "Run `python ingest_healthcare.py` first."
        )

    client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
    collection_names = {item.name for item in client.list_collections()}
    if COLLECTION_NAME not in collection_names:
        raise FileNotFoundError(
            f"Chroma collection '{COLLECTION_NAME}' was not found. "
            "Run `python ingest_healthcare.py` first."
        )

    collection = client.get_collection(name=COLLECTION_NAME)
    metadata = collection.metadata or {}
    if metadata.get("hnsw:space") != "cosine":
        raise ValueError(
            f"Chroma collection '{COLLECTION_NAME}' must use cosine distance."
        )
    if collection.count() == 0:
        raise ValueError(
            f"Chroma collection '{COLLECTION_NAME}' is empty. "
            "Run `python ingest_healthcare.py` first."
        )
    first_record = collection.get(
        limit=1,
        include=["metadatas", "embeddings"],
    )
    first_metadata = (first_record["metadatas"] or [None])[0] or {}
    if first_metadata.get("embedding_model") != EMBEDDING_MODEL_NAME:
        raise ValueError(
            "The indexed embedding model does not match EMBEDDING_MODEL. "
            "Run `python ingest_healthcare.py` to rebuild the index."
        )
    stored_embeddings = first_record["embeddings"]
    if stored_embeddings is None or len(stored_embeddings) == 0:
        raise ValueError(
            f"Chroma collection '{COLLECTION_NAME}' has no stored embeddings."
        )
    stored_dimension = len(stored_embeddings[0])
    recorded_dimension = first_metadata.get("embedding_dimension")
    if stored_dimension != embedding_dimension or (
        recorded_dimension is not None
        and int(recorded_dimension) != embedding_dimension
    ):
        raise ValueError(
            f"The collection uses {stored_dimension}-dimensional vectors, but "
            f"EMBEDDING_DIMENSION is {embedding_dimension}. Run "
            "`python ingest_healthcare.py` with the configured collection."
        )

    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    model_dimension = model.get_embedding_dimension()
    if embedding_dimension > model_dimension:
        raise ValueError(
            f"EMBEDDING_DIMENSION cannot exceed {model_dimension} for "
            f"{EMBEDDING_MODEL_NAME}."
        )
    return model, collection


def retrieve(
    question: str,
    model: SentenceTransformer,
    collection: chromadb.Collection,
    embedding_dimension: int,
) -> list[tuple[str, float]]:
    result_count = min(3, collection.count())
    if result_count == 0:
        return []

    query_embedding = model.encode(
        question,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    query_embedding = truncate_embeddings(
        np.asarray(query_embedding, dtype=np.float32),
        truncate_dim=embedding_dimension,
    )
    results = collection.query(
        query_embeddings=[np.asarray(query_embedding, dtype=np.float32).tolist()],
        n_results=result_count,
        include=["documents", "distances"],
    )
    documents = results["documents"][0] or []
    distances = results["distances"][0] or []
    # Chroma's cosine distance is 1 minus cosine similarity.
    return [
        (text, 1.0 - float(distance))
        for text, distance in zip(documents, distances)
        if text is not None
    ]


def generate_answer(
    question: str,
    matches: list[tuple[str, float]],
    history: list[dict[str, str]],
) -> str:
    api_key = os.getenv("GROQ_API_KEY")
    base_url = os.getenv("GROQ_BASE_URL", DEFAULT_GROQ_BASE_URL)
    missing_settings = [
        name
        for name, value in (("GROQ_API_KEY", api_key), ("GROQ_MODEL", GROQ_MODEL_NAME))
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
    messages = [
        {
            "role": "system",
            "content": (
                "Answer using the supplied healthcare context and the conversation "
                "only. If the context does not contain the answer, say so. Provide "
                "general educational information, not a diagnosis or personalized "
                "treatment advice."
            ),
        },
        *history[-8:],
        {
            "role": "user",
            "content": f"Retrieved context:\n{context}\n\nQuestion: {question}",
        },
    ]
    client = OpenAI(api_key=api_key, base_url=base_url)
    response = client.chat.completions.create(
        model=GROQ_MODEL_NAME,
        messages=messages,
        temperature=0.2,
    )
    answer = response.choices[0].message.content
    if not answer:
        raise ValueError("The LLM returned an empty answer.")
    return answer


st.title("Healthcare Knowledge Chat")
st.caption(
    "Ask questions against the healthcare knowledge already indexed in Chroma. "
    "To add or refresh source data, run `python ingest_healthcare.py`."
)

try:
    embedding_model, collection = load_retriever(EMBEDDING_DIMENSION)
except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
    st.error(f"Could not connect to the healthcare index: {error}")
    st.stop()

st.sidebar.success(f"Connected to {collection.count()} indexed chunks.")
st.sidebar.caption(f"Embedding model: `{EMBEDDING_MODEL_NAME}`")
st.sidebar.caption(f"Vector dimension: `{EMBEDDING_DIMENSION}`")
st.sidebar.caption(f"Chroma collection: `{COLLECTION_NAME}`")
st.sidebar.caption(f"Persistent store: `{CHROMA_DB_DIR.name}`")

if "chat_messages" not in st.session_state:
    st.session_state["chat_messages"] = []

if st.sidebar.button("New conversation"):
    st.session_state["chat_messages"] = []
    st.rerun()

for message in st.session_state["chat_messages"]:
    with st.chat_message(message["role"]):
        if message.get("error"):
            st.error(message["content"])
        else:
            st.markdown(message["content"])

        matches = message.get("matches", [])
        if matches:
            with st.expander("Retrieved sources"):
                for rank, (text, similarity) in enumerate(matches, start=1):
                    st.markdown(f"**#{rank} · cosine similarity {similarity:.4f}**")
                    st.write(text)

prompt = st.chat_input("Ask a question about the healthcare information")
if prompt:
    messages = st.session_state["chat_messages"]
    history = [
        {"role": message["role"], "content": message["content"]}
        for message in messages
        if not message.get("error")
    ]
    messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching the healthcare index..."):
            try:
                ranked_matches = retrieve(
                    prompt,
                    embedding_model,
                    collection,
                    EMBEDDING_DIMENSION,
                )
                answer = generate_answer(prompt, ranked_matches, history)
                answer_message = {
                    "role": "assistant",
                    "content": answer,
                    "matches": ranked_matches,
                }
            except (APIError, ValueError) as error:
                error_message = f"Could not generate an answer: {error}"
                st.error(error_message)
                answer_message = {
                    "role": "assistant",
                    "content": error_message,
                    "error": True,
                    "matches": [],
                }

        if not answer_message.get("error"):
            st.markdown(answer_message["content"])
            with st.expander("Retrieved sources"):
                for rank, (text, similarity) in enumerate(
                    answer_message["matches"],
                    start=1,
                ):
                    st.markdown(f"**#{rank} · cosine similarity {similarity:.4f}**")
                    st.write(text)

    messages.append(answer_message)
