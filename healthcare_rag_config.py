from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
CHROMA_DB_DIR = APP_DIR / "healthcare_chroma"
COLLECTION_NAME = "healthcare"

load_dotenv(APP_DIR / ".env")
load_dotenv(PROJECT_ROOT / ".env")

EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
).strip()
EMBEDDING_DIMENSION = 384
GROQ_MODEL_NAME = os.getenv("GROQ_MODEL", "").strip()
DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1"
