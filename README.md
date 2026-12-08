# Databricks GenAI Airbnb RAG & Agent

End-to-end Retrieval Augmented Generation (RAG) and tool-calling AI agent project built on Databricks using Unity Catalog, Databricks Vector Search, LangChain, MLflow GenAI Evaluation, and Databricks Foundation Model APIs over the San Francisco Airbnb sample dataset.

## Pipeline Architecture

```text
SF Airbnb CSV Volume
  -> 01_data_prep.py     (Raw -> Silver Delta tables, HTML cleanup, contextual chunking + CDF)
  -> 02_index.py         (Vector Search endpoint & Delta Sync index with databricks-gte-large-en)
  -> 03_rag_chain.py     (LangChain retriever + prompt + Llama 3.3 70B RAG chain)
  -> 04_evaluation.py    (MLflow PyFunc model logging, GenAI scorers, Unity Catalog registration)
  -> 05_uc_functions.py  (Unity Catalog SQL function tool: count_listings)
  -> 06_agent.py         (Multi-tool agent combining UC SQL function + Vector Search retriever)
```

## Project Files

| File | Purpose |
| --- | --- |
| `airbnb_config.py` | Shared Unity Catalog names, chunking settings, Vector Search/LLM endpoints, and MLflow paths |
| `01_data_prep.py` | Ingests Airbnb CSV into raw/silver Delta tables, strips HTML, creates contextual chunks, and enables Change Data Feed |
| `02_index.py` | Creates/waits on the Vector Search endpoint and Delta Sync index, then tests semantic, filtered, and hybrid search queries |
| `03_rag_chain.py` | Builds and tests a LangChain RAG pipeline backed by `DatabricksVectorSearch` and `ChatDatabricks` |
| `rag_chain.py` | Packagable MLflow `PythonModel` wrapper (`AirbnbRAGModel`) for logging and serving the RAG chain |
| `04_evaluation.py` | Logs `rag_chain.py` with model resources, runs `mlflow.genai.evaluate()` with built-in and custom scorers, and registers the champion model in Unity Catalog |
| `05_uc_functions.py` | Creates and validates the `workspace.airbnb.count_listings` Unity Catalog SQL function |
| `06_agent.py` | Builds a tool-calling agent combining `UCFunctionToolkit` (`count_listings`) and a custom `search_listings` Vector Search tool |

## Prerequisites & Setup

1. A Databricks workspace with Unity Catalog, Vector Search, and Foundation Model APIs enabled (`databricks-gte-large-en` and `databricks-meta-llama-3-3-70b-instruct`).
2. Access to the Airbnb sample dataset volume (`/Volumes/databricks_airbnb_sample_data/v01/sf-listings/sf-airbnb.csv`) or update `RAW_SOURCE_PATH`, `CATALOG`, and `SCHEMA` in `airbnb_config.py`.
3. Import the repo into Databricks using **Git Folders** (or upload the files to a workspace folder).
4. Optional: if you enable explicit MLflow experiment tracking in `04_evaluation.py`, set `DATABRICKS_USER` (your Databricks email) or `MLFLOW_EXPERIMENT_PATH` as an environment variable.
5. Run notebooks `01_data_prep.py` through `06_agent.py` in order.

## Key Stack

- **Data & Governance:** Databricks Delta Lake, PySpark, Pandas UDFs, Unity Catalog (Tables, Functions, Registered Models)
- **Retrieval:** Databricks AI/Vector Search (Delta Sync Index, Hybrid & Metadata-Filtered Search), `databricks-gte-large-en`
- **Generation & Agents:** `databricks-meta-llama-3-3-70b-instruct`, `databricks-langchain`, `UCFunctionToolkit`
- **MLOps & Evaluation:** MLflow PyFunc (`models-from-code`), MLflow Autologging, `mlflow.genai.evaluate` (Safety, Correctness, Groundedness, Relevance, Guidelines, custom `@scorer`)
