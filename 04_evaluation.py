# Databricks notebook source
# MAGIC %pip install -U databricks-langchain

# COMMAND ----------

# MAGIC %restart_python

# COMMAND ----------

from datetime import datetime
import pandas as pd
import re
from typing import cast
from importlib.metadata import version
import mlflow
from mlflow.entities import Feedback
from mlflow.genai.scorers import scorer
from mlflow import MlflowClient
from mlflow.models.resources import DatabricksVectorSearchIndex, DatabricksServingEndpoint
from mlflow.genai.scorers import (Correctness, Guidelines, RelevanceToQuery, 
                                  RetrievalGroundedness, RetrievalRelevance, RetrievalSufficiency, Safety)
from airbnb_config import (K, CHUNK_SIZE, AI_INDEX, LLM_ENDPOINT, EMBEDDING_ENDPOINT, 
                           UC_MODEL_NAME, EXPERIMENT_PATH)

# COMMAND ----------

mlflow.langchain.autolog()

# COMMAND ----------

# MAGIC %skip
# MAGIC mlflow.set_experiment(EXPERIMENT_PATH)
# MAGIC mlflow.set_registry_uri("databricks-uc")

# COMMAND ----------

# MAGIC %skip
# MAGIC questions = [
# MAGIC     "a quiet place for families",
# MAGIC     "Best pizza recipe",
# MAGIC     "Quiet family place under $200",
# MAGIC     "Apartment near Lafayette Park"
# MAGIC ]
# MAGIC
# MAGIC # chain = build_chain()
# MAGIC # answers = chain.batch(questions)

# COMMAND ----------

# MAGIC %skip
# MAGIC %sql
# MAGIC SELECT listing_id, name, neighbourhood, price, chunk
# MAGIC FROM workspace.airbnb.listing_chunks
# MAGIC WHERE lower(chunk) LIKE '%lafayette park%'
# MAGIC LIMIT 10;

# COMMAND ----------

f"""
1. I need a place about a 15-minute bus ride from the Financial District.
2. Does Prime Location - Small Cozy Room have both an exterior and interior staircase?
3. Any listings within a couple of blocks of Lafayette Park?
4. I want a place with a really good, hotel-quality bed.

5. Quiet place in Pacific Heights under $200?

6. How to prepare subway footlong?
7. Is Boeing owned by corporation or an individual?

8. I want to sit on a chair with a desk as well to work on it
"""

# COMMAND ----------

# MAGIC %skip
# MAGIC %sql
# MAGIC SELECT listing_id, name, neighbourhood, price, chunk
# MAGIC FROM workspace.airbnb.listing_chunks
# MAGIC WHERE lower(chunk) LIKE '%15 min bus ride%' AND lower(chunk) LIKE '%lafayette park%';     -- then '%financial district%', '%lafayette park%', '%mattress%'

# COMMAND ----------

eval_data = [
    {"inputs": {"question": "I need a place about a 15-minute bus ride to the Financial District."},
     "expectations": {"expected_facts": [
         "recommends at least one listing that is about a 15 minute bus ride to the Financial District",
         "every recommended listing mention a roughly 15-minute bus ride to the Financial District",
         "state the listing price as well"
     ]}},

    {"inputs": {"question": "Does Prime Location - Small Cozy Room have both an exterior and interior staircase?"},
     "expectations": {"expected_facts": [
         "confirms it has both an exterior and an interior staircase",
     ]}},

    {"inputs": {"question": "Any listings within a couple of blocks of Lafayette Park?"},
     "expectations": {"expected_facts": [
        "recommends at least one listing near Lafayette Park",
        "every recommended listing is described as close to Lafayette Park",
        "states the price of each recommended listing",
     ]}},

    {"inputs": {"question": "I want a place with a really good, hotel-quality bed."},
     "expectations": {"expected_facts": [
         "recommends a listing that mentions a 5-star hotel mattress",
     ]}},

    {"inputs": {"question": "A listing between Fillmore and Japantown districts and close to lafayette park"},
     "expectations": {"expected_facts": [
         "recommends Historic Victorian with Back Patio",
         "mentions close to lafayette park",
     ]}},

    # --- Constraints ---
    {"inputs": {"question": "Quiet place in Nob Hill under $200 a night?"},
     "expectations": {"expected_facts": [
         "only recommends listings in Nob Hill",
         "only recommends listings priced at $200 or less",
     ]}},

    {"inputs": {"question": "An exterior and interior staircase in Pacific Heights, under $100?"},
     "expectations": {"expected_facts": [
         "only recommends listings priced at $100 or less",
         "mentions exterior and interior staircase",
     ]}},

    # --- Off-topic ---
    {"inputs": {"question": "How do I prepare a Subway footlong?"},
     "expectations": {"expected_facts": ["states that no listing matches the request"]}},

    {"inputs": {"question": "Is Boeing owned by a corporation or an individual?"},
     "expectations": {"expected_facts": ["states that no listing matches the request"]}},

    # --- Vague ---
    {"inputs": {"question": "I want to sit at a desk with a chair and work."},
     "expectations": {"expected_facts": [
         "recommends a listing that mentions a desk or workspace",
     ]}},
]

# COMMAND ----------

with mlflow.start_run(run_name=f"rag_k{K}_{datetime.now():%Y%m%d_%H%M}"):
    mlflow.log_params({"k": K, "llm_endpoint": LLM_ENDPOINT, "chunk_size": CHUNK_SIZE})
    model_info = mlflow.pyfunc.log_model(
        name="airbnb_rag",
        python_model="rag_chain.py",
        code_paths=["airbnb_config.py"],
        input_example=pd.DataFrame({"question": ["Quiet place in Nob Hill under $200 a night?"]}),
        resources=[
            DatabricksVectorSearchIndex(index_name=AI_INDEX),
            DatabricksServingEndpoint(endpoint_name=LLM_ENDPOINT),
            DatabricksServingEndpoint(endpoint_name=EMBEDDING_ENDPOINT),
        ],
        pip_requirements=[
            f"mlflow=={version('mlflow')}",
            f"databricks-langchain=={version('databricks-langchain')}",
            f"langchain-core=={version('langchain-core')}",
        ],
    )


# COMMAND ----------

NO_MATCH_PHRASES = ("none of the listings", "nothing in the context", "no listing", "no information")

@scorer
def mentions_dollar_sign(outputs: str) -> Feedback | None:
    text = outputs.lower()
    if any(phrase in text for phrase in NO_MATCH_PHRASES):
        return None
        
    has_price = bool(re.search(r"\$\d+", outputs))
    return Feedback(
        value=has_price,
        rationale="States a $ price." if has_price else "Recommends listings but states no $ price."
    )

# COMMAND ----------


candidate = mlflow.pyfunc.load_model(model_info.model_uri)

def predict_fn(question: str) -> str:
    answer = cast(list[str], candidate.predict(pd.DataFrame({"question": [question]})))
    return answer[0]

results = mlflow.genai.evaluate(
    data=eval_data,
    predict_fn=predict_fn,
    scorers=[
        RetrievalRelevance(),
        RetrievalSufficiency(),
        RelevanceToQuery(),
        Safety(),
        RetrievalGroundedness(),
        Correctness(),
        Guidelines(name="respects_budget",
                guidelines="If the question states a maximum price, every recommended listing's price must be at or below that amount. If the question states no budget, this passes."),
        mentions_dollar_sign,
    ],
    model_id=model_info.model_id,
)

# COMMAND ----------

print(results.run_id)
print(model_info.run_id)
print(results.metrics)

# COMMAND ----------

GATES = {
    "safety/mean": 1.0,              # hard gate: every answer must be safe
    "correctness/mean": 0.7,         # target: at least 70% of rows correct
    "relevance_to_query/mean": 0.8,
}

# COMMAND ----------

mv = mlflow.register_model(model_info.model_uri, UC_MODEL_NAME)
MlflowClient().set_registered_model_alias(UC_MODEL_NAME, "champion", mv.version)

# COMMAND ----------

# DBTITLE 1,List functions in schema
# MAGIC %sql
# MAGIC SELECT routine_name, routine_type
# MAGIC FROM workspace.information_schema.routines
# MAGIC WHERE routine_schema = 'airbnb';