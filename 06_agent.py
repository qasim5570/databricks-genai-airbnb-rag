# Databricks notebook source
# MAGIC %pip install -U databricks-langchain
# MAGIC %pip install -q "langgraph-prebuilt==1.0.8"
# MAGIC %restart_python

# COMMAND ----------

# MAGIC %pip show langchain langchain-core langgraph langgraph-prebuilt databricks-langchain
# MAGIC # %sh pip check

# COMMAND ----------

import os
import sys
sys.path.insert(0, os.getcwd())

from airbnb_config import EMBEDDING_ENDPOINT, AI_INDEX, METADATA_COLUMNS, K, LLM_ENDPOINT

import mlflow
from databricks_langchain.vectorstores import DatabricksVectorSearch
from databricks_langchain import ChatDatabricks, UCFunctionToolkit
from langchain_core.tools import tool
from langchain.agents import create_agent

# COMMAND ----------

mlflow.langchain.autolog()

# COMMAND ----------

SYSTEM_PROMPT = """You help guests find Airbnb listings in San Francisco.

Tools:
- Use the count_listings tool for questions about how many listings match (numbers, totals, "how many").
- Use the search_listings tool to find, describe or recommend specific listings.
  Pass neighbourhood and max_nightly_price only when the guest mentions them.
- If a question needs both a number and recommendations, use both tools.

Rules:
- Only state listings, prices and numbers that come from tool results. Never invent a listing or a number.
- When recommending, give up to 3 listings, each as:
  Name — Neighbourhood — Price
  followed by one sentence on why it fits the request.
- If the tools return nothing suitable, say so.
- If the question is not about Airbnb listings in San Francisco, politely say that you can only
  help with San Francisco Airbnb listings, and do not call any tool."""

# COMMAND ----------

vector_store = DatabricksVectorSearch(
    index_name=AI_INDEX,
    columns=METADATA_COLUMNS # "chunk_id", "listing_id", "name", "neighbourhood", "room_type", "price",
)

# COMMAND ----------

def format_docs(docs) -> str:
    entries = []
    for i, d in enumerate(docs, start=1):
        name = d.metadata.get("name", "Unknown listing")
        neighbourhood = d.metadata.get("neighbourhood", "Unknown neighbourhood")
        price = d.metadata.get("price")
        price_text = f"${price:.0f}" if price is not None else "price not listed"
        entries.append(f"[{i}] {name} — {neighbourhood} — {price_text}\n{d.page_content}")
    return "\n\n---\n\n".join(entries)

# COMMAND ----------

@tool
def search_listings(query: str, neighbourhood: str | None = None,
                    max_nightly_price: float | None = None) -> str:
    """Find specific San Francisco Airbnb listings that match a description,
    such as "quiet", "near Lafayette Park" or "good for families".
    Use it to recommend or describe listings, not to count them.

    Args:
        query: what the guest is looking for, in plain words.
        neighbourhood: exact neighbourhood name, e.g. "Mission" or "Nob Hill". Omit if not mentioned.
        max_nightly_price: maximum price per night in USD. Omit if no budget is mentioned.
    """
    filters = {}
    if neighbourhood is not None:
        filters["neighbourhood"] = neighbourhood
    if max_nightly_price is not None:
        filters["price <="] = max_nightly_price
    docs = vector_store.similarity_search(query, k=K, filter=filters or None)
    return format_docs(docs)


# COMMAND ----------

toolkit = UCFunctionToolkit(function_names=["workspace.airbnb.count_listings"])
tools = toolkit.tools + [search_listings]

# COMMAND ----------

llm = ChatDatabricks(endpoint=LLM_ENDPOINT)

agent = create_agent(
    llm,
    tools=tools,
    system_prompt=SYSTEM_PROMPT,
)

# Invoke the agent
'''
response = agent.invoke(
    {"messages": [{"role": "user", "content": "Classify a $220 listing."}]}
)
'''

# COMMAND ----------


response = agent.invoke(
    {"messages": [{"role": "user", "content": "How many listings in the Mission are under $100, and which one is the quietest?"}]}
)


# COMMAND ----------

print(agent.get_input_jsonschema())

# COMMAND ----------

print(search_listings.invoke({"query": "nice place", "max_nightly_price": 80}))

# COMMAND ----------

t = tools[0]
print(f"NAME:\n{t.name} \
    \n\nDESCRIPTION:\n{t.description} \
    \n\nARGS:\n{t.args} \
    \n\nTEST:\n{t.invoke({'neighbourhood_name': 'Mission', 'max_nightly_price': 100})}"
)