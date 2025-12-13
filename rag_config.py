# RAG Configuration for Mining AI System
"""
Configuration module for RAG (Retrieval-Augmented Generation) system.
Uses MySQL database, hybrid embeddings, and 15-minute update schedule.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# =============================================================================
# MySQL Database Configuration
# =============================================================================
MYSQL_CONFIG = {
    "host": os.getenv("MYSQL_HOST", "127.0.0.1"),
    "port": int(os.getenv("MYSQL_PORT", 3306)),
    "user": os.getenv("MYSQL_USER", "root"),
    "password": os.getenv("MYSQL_PASSWORD", ""),
    "database": os.getenv("MYSQL_DATABASE", "miningv")
}

# =============================================================================
# Backend API Configuration
# =============================================================================
BACKEND_PORT = int(os.getenv("BACKEND_PORT", 7000))
BACKEND_URL = f"http://localhost:{BACKEND_PORT}"

# =============================================================================
# Hybrid Embedding Configuration
# =============================================================================
# Local model (free, runs locally)
LOCAL_EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# OpenAI model (paid, more accurate)
OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"

# Hybrid weights (must sum to 1.0)
HYBRID_WEIGHTS = {
    "local": 0.3,   # 30% weight for local embeddings
    "openai": 0.7   # 70% weight for OpenAI embeddings
}

# OpenAI API Key (loaded from .env)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# =============================================================================
# RAG Scheduler Configuration
# =============================================================================
UPDATE_INTERVAL_MINUTES = 15  # Refresh embeddings every 15 minutes

# =============================================================================
# Dataset Tables Configuration
# =============================================================================
DATASET_TABLES = [
    {
        "name": "weather_data",
        "primary_key": "id",
        "text_columns": ["mine_id", "remark"],
        "description": "Data cuaca harian per tambang"
    },
    {
        "name": "equipment_inventory",
        "primary_key": "equipment_id",
        "text_columns": ["equipment_id", "mine_id", "equipment_type", "brand", "model"],
        "description": "Inventaris alat berat"
    },
    {
        "name": "mine_master",
        "primary_key": "mine_id",
        "text_columns": ["mine_id", "mine_name", "location", "region", "status", "remarks"],
        "description": "Data master tambang"
    },
    {
        "name": "production_constraints",
        "primary_key": "constraint_id",
        "text_columns": ["mine_id", "equipment_id", "constraint_type", "remarks"],
        "description": "Kendala produksi operasional"
    },
    {
        "name": "effective_capacity",
        "primary_key": "effcap_id",
        "text_columns": ["mine_id", "equipment_id", "road_condition", "weather_condition", "remark"],
        "description": "Kapasitas efektif per equipment"
    },
    {
        "name": "production_plan",
        "primary_key": "plan_id",
        "text_columns": ["mine_id", "status"],
        "description": "Rencana produksi mingguan"
    },
    {
        "name": "road_condition",
        "primary_key": "id",
        "text_columns": ["mine_id", "road_segment", "condition"],
        "description": "Kondisi jalan tambang"
    },
    {
        "name": "shipping_schedule",
        "primary_key": "id",
        "text_columns": ["mine_id", "destination", "status"],
        "description": "Jadwal pengiriman batubara"
    }
]

# Table name lookup
TABLE_NAMES = [t["name"] for t in DATASET_TABLES]

# =============================================================================
# Embedding Storage Configuration
# =============================================================================
RAG_EMBEDDINGS_TABLE = "rag_embeddings"
EMBEDDING_DIMENSION = 384  # Dimension for all-MiniLM-L6-v2 (local model)

# =============================================================================
# Similarity Search Configuration
# =============================================================================
DEFAULT_TOP_K = 5  # Default number of results to return
SIMILARITY_THRESHOLD = 0.5  # Minimum similarity score to include in results
