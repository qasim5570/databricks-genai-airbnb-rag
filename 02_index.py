# Databricks notebook source
# MAGIC %pip install databricks-ai-search
# MAGIC
# MAGIC %restart_python

# COMMAND ----------

from airbnb_config import *

import pandas as pd

# COMMAND ----------

# MAGIC %md
# MAGIC ### Creating an Endpoint

# COMMAND ----------

from databricks.ai_search.client import AISearchClient

client = AISearchClient()

if client.endpoint_exists(name="ai_airbnb_endpoint"):
  client.wait_for_endpoint(name="ai_airbnb_endpoint")
else:
    client.create_endpoint_and_wait(
        name="ai_airbnb_endpoint",
        endpoint_type="STANDARD"
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ### Creating Index on Endpoint

# COMMAND ----------

if client.index_exists(index_name=AI_INDEX):
    index = client.get_index(index_name=AI_INDEX)
    index.wait_until_ready()
else:
    index = client.create_delta_sync_index_and_wait(
        endpoint_name="ai_airbnb_endpoint",
        source_table_name="workspace.airbnb.listing_chunks",
        index_name=AI_INDEX,
        pipeline_type="TRIGGERED",
        primary_key="chunk_id",
        embedding_source_column="chunk",
        embedding_model_endpoint_name="databricks-gte-large-en"
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ### Querying the Index

# COMMAND ----------

# MAGIC %sql
# MAGIC select distinct neighbourhood, room_type from workspace.airbnb.listing_chunks;

# COMMAND ----------

AI_ENDPOINT = "ai_airbnb_endpoint"
AI_INDEX = "workspace.airbnb.airbnb_listings_ai_index"
index = client.get_index(endpoint_name=AI_ENDPOINT, index_name=AI_INDEX)


def to_df(results: dict) -> pd.DataFrame:
    """Turn a similarity_search response into a DataFrame - Author: Claude"""
    cols = [c["name"] for c in results["manifest"]["columns"]]
    rows = results.get("result", {}).get("data_array", [])
    return pd.DataFrame(rows, columns=cols)

results = index.similarity_search(
    query_text="quiet place good for families",
    columns=["chunk_id", "name", "neighbourhood", "price", "chunk"],
    num_results=5,
)

results

# COMMAND ----------

# Query 1 
results = index.similarity_search(
    query_text="quiet place good for families",
    columns=["chunk_id", "name", "neighbourhood", "price", "chunk"],
    num_results=5,
)

display(to_df(results))

# COMMAND ----------

# Query 2
results = index.similarity_search(
    query_text="peaceful apartment suitable for kids",
    columns=["chunk_id", "name", "neighbourhood", "price", "chunk"],
    num_results=5,
)

display(to_df(results))

# COMMAND ----------

#Query 3
results = index.similarity_search(
    query_text="quiet place good for families",
    columns=["chunk_id", "name", "neighbourhood", "price", "chunk"],
    filters={"neighbourhood": ["Bayview", "Bernal Heights"]},
    num_results=5
)

display(to_df(results))

# COMMAND ----------

# Query 4
results = index.similarity_search(
    query_text="quiet place good for families with price under $200",
    columns=["chunk_id", "name", "neighbourhood", "price", "chunk"],
    filters={"price <": 200},
    num_results=5
)

display(to_df(results))

# COMMAND ----------

# Query 5a
results = index.similarity_search(
    query_text=f"apartments near Lafayette Park",
    columns=["chunk_id", "name", "neighbourhood", "price", "chunk"],
    num_results=5
)

display(to_df(results))

# COMMAND ----------

# Query 5b
results = index.similarity_search(
    query_text=f"apartments near Lafayette Park",
    columns=["chunk_id", "name", "neighbourhood", "price", "chunk"],
    query_type="hybrid",
    num_results=5
)

display(to_df(results))

# COMMAND ----------

# Query 6
results = index.similarity_search(
    query_text=f"best pizza recipe",
    columns=["chunk_id", "name", "neighbourhood", "price", "chunk"],
    num_results=5
)

display(to_df(results))