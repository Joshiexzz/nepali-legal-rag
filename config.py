import os
from pathlib import Path
from dotenv import load_dotenv

# Force load variables from .env as soon as config.py is imported
load_dotenv(override=True)

BASE_DIR = Path(__file__).resolve().parent

# Data Paths
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "Raw_Legal_Cases.json"
PROCESSED_DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_legal_cases.jsonl"
CHUNKS_OUTPUT_PATH = BASE_DIR / "data" / "processed" / "hierarchical_chunks.jsonl"
QDRANT_DB_PATH = BASE_DIR / "data" / "qdrant_storage"

# Retrieval & Chunking Configuration
MAX_PARENT_CHUNK_SIZE = 4000
CHILD_CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# Embedding Model (Cross-Lingual Support: English Query -> Nepali Vector)
EMBEDDING_MODEL_NAME = "alphaedge-ai/multilingual-e5-large-nep-16384"
COLLECTION_NAME = "nepali_najir_collection"

# LLM API Config - Checks all common environment key names dynamically
LLM_API_KEY = (
    os.getenv("GEMINI_API_KEY") or 
    os.getenv("LLM_API_KEY") or 
    os.getenv("GOOGLE_API_KEY")
)