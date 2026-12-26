"""
config.py: shared settings for the Airbnb GenAI project.

Only plain values live here: no Spark, no clients, no secrets.
"""

# ---------------------------------------------------------------------------
# Unity Catalog location
# ---------------------------------------------------------------------------
CATALOG = "workspace"
SCHEMA = "airbnb"

# ---------------------------------------------------------------------------
# Unity Catalog function
# ---------------------------------------------------------------------------
UC_COUNT_FUNCTION = f"{CATALOG}.{SCHEMA}.count_listings"

# ---------------------------------------------------------------------------
# Tables (raw → silver → chunks)
# ---------------------------------------------------------------------------
RAW_SOURCE_PATH = "/Volumes/databricks_airbnb_sample_data/v01/sf-listings/sf-airbnb.csv"

RAW_TABLE = f"{CATALOG}.{SCHEMA}.airbnb_listings_raw"
SILVER_TABLE = f"{CATALOG}.{SCHEMA}.airbnb_listings_silver"
CHUNK_TABLE = f"{CATALOG}.{SCHEMA}.listing_chunks"

# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
CHUNK_SIZE = 500        # characters (~125 tokens); must fit the embedding model's token limit
CHUNK_OVERLAP = 50      # characters (~10%)

# ---------------------------------------------------------------------------
# AI Search (Vector Search)
# ---------------------------------------------------------------------------
AI_ENDPOINT = "ai_airbnb_endpoint"
AI_INDEX = f"{CATALOG}.{SCHEMA}.airbnb_listings_ai_index"
EMBEDDING_ENDPOINT = "databricks-gte-large-en"

PRIMARY_KEY = "chunk_id"
TEXT_COLUMN = "chunk"
METADATA_COLUMNS = ["chunk_id", "listing_id", "name", "neighbourhood", "room_type", "price", "source_type"]
FILTER_COLUMNS = ["neighbourhood", "room_type", "price"]

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
K = 5                   # chunks returned per question

# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------
LLM_ENDPOINT = "databricks-meta-llama-3-3-70b-instruct"
LLM_TEMPERATURE = 0.1

# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------
PROMPT_NAME = f"{CATALOG}.{SCHEMA}.agent_system_prompt"
PROMPT_ALIAS = "production"

# ---------------------------------------------------------------------------
# MLflow
# ---------------------------------------------------------------------------
EXPERIMENT_PATH = "/Shared/experiments_airbnb/airbnb_rag"
UC_MODEL_NAME = f"{CATALOG}.{SCHEMA}.airbnb_rag"
