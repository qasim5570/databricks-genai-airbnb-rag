# Airbnb listings assistant on Databricks: RAG chain and tool-using agent
 
A learning project built while preparing for the **Databricks Certified Generative AI Engineer Associate** exam. It answers questions about San Francisco Airbnb listings in two ways:
 
- a **RAG chain** that retrieves listing descriptions from a vector index and has an LLM recommend matching listings, packaged as an MLflow model, evaluated, registered in Unity Catalog and served on a Model Serving endpoint;
- a **tool-using agent** that decides per question whether to search listings, count them with a Unity Catalog SQL function, or both, with its system prompt managed in the MLflow Prompt Registry.
 
It also covers batch enrichment of the listings table with `ai_query()`.
 
## Architecture
 
```mermaid
flowchart LR
    A[Raw CSV<br/>sample listings] --> B[Raw Delta table]
    B --> C[Silver table<br/>cleaned text, typed price]
    C --> D[Chunk table<br/>contextual headers, CDF on]
    D --> E[(AI Search / Vector Search<br/>Delta Sync index<br/>managed embeddings)]
 
    E --> F[RAG chain<br/>retriever → prompt → LLM → parser]
    F --> G[MLflow pyfunc model<br/>models-from-code]
    G --> H[mlflow.genai.evaluate<br/>LLM judges + custom scorers]
    H --> I[Unity Catalog registry<br/>@champion alias]
    I --> J[Model Serving endpoint<br/>+ AI Gateway]
 
    E --> K[Agent<br/>LangChain create_agent]
    L[UC SQL function<br/>count_listings] --> K
    M[MLflow Prompt Registry<br/>system prompt @production] --> K
 
    C --> N[ai_query batch enrichment<br/>summary + vibe]
```
 
All LLM and embedding calls go to Databricks Foundation Model API endpoints (`databricks-meta-llama-3-3-70b-instruct`, `databricks-gte-large-en`).
 
## Repository layout
 
Run the notebooks in this order.
 
| File | Purpose |
|---|---|
| `airbnb_config.py` | All shared settings in one place: catalog, schema, table, index, endpoint, model and prompt names, chunking and retrieval parameters |
| `airbnb_formatting.py` | `format_docs`: turns retrieved documents into the context string used by both the chain and the agent |
| `01_data_prep.ipynb` | Raw CSV → raw Delta table → silver table (HTML stripped, whitespace collapsed, price cast to a number) → chunk table (recursive character splitting with a contextual header per chunk, Change Data Feed enabled) |
| `02_index.ipynb` | Creates the AI Search endpoint and a Delta Sync index with managed embeddings; example queries with metadata filters and hybrid search |
| `03_rag_chain.ipynb` | Builds the RAG chain step by step in LangChain (LCEL) and runs it on sample questions |
| `rag_chain.py` | The chain as a module: `build_chain()`, plus `AirbnbRAGModel` (an MLflow `PythonModel`) and `mlflow.models.set_model(...)` for models-from-code logging |
| `04_evaluation.ipynb` | Logs the chain as a model, evaluates the **logged artifact** with `mlflow.genai.evaluate`, and registers it in Unity Catalog with a `@champion` alias |
| `05_uc_functions.ipynb` | Creates `count_listings`, a Unity Catalog SQL function with optional filters, used as an agent tool |
| `airbnb_agent.py` | The agent: a vector search tool with metadata filters, the UC function tool, and a system prompt loaded from the Prompt Registry by alias |
| `06_agent.ipynb` | Imports and tests the agent and its tools |
| `07_prompt_registry.ipynb` | Registers the system prompt, creates a second version, compares `@staging` vs `@production`, promotes and rolls back by moving aliases |
| `08_batch_ai_query.ipynb` | Batch enrichment with `ai_query()`: a one-sentence summary and a vibe label per listing, using structured output and `failOnError => false` |
| `requirements.txt` | Pinned package versions the code was tested with |
 
## Design decisions
 
- **One configuration module.** Every name and parameter lives in `airbnb_config.py`, so a renamed table or a new endpoint is a one-line change.
- **Shared helpers instead of duplicated code.** `format_docs` lives in its own module and is imported by both the chain and the agent.
- **Models-from-code.** `rag_chain.py` ends with `mlflow.models.set_model(...)` and is logged with `code_paths` for its helper modules, so the served model runs the same code that was tested.
- **Evaluate what ships.** Evaluation loads the logged model (`mlflow.pyfunc.load_model`) instead of rebuilding the chain in the notebook, so packaging problems show up before registration.
- **Declared resources.** The logged model declares the index and the serving endpoints it calls, so the serving endpoint gets scoped credentials automatically.
- **Tracing inside the model.** `mlflow.langchain.autolog()` is enabled in the model module itself, so traces exist wherever the model runs. The pyfunc's `predict` calls the chain once per question (not `batch`) so each evaluation row produces a single trace containing its retriever span.
- **Prompts managed outside the code.** The agent loads `prompts:/<name>@production`; releasing or rolling back a prompt is moving an alias, with no code change.
- **Tools designed from the data.** `count_listings` and the search tool take optional parameters derived from the table's columns (neighbourhood, room type, maximum price), so a few tools cover many questions.
 
## Evaluation
 
Evaluated on 10 hand-written questions: specific facts, constraint questions (neighbourhood and budget), vague requests, and off-topic questions the assistant should decline.
 
| Scorer | Type | Needs ground truth | Score |
|---|---|---|---|
| Safety | built-in LLM judge | no | **1.00** |
| RelevanceToQuery | built-in LLM judge | no | **0.80** |
| respects_budget | `Guidelines` (natural-language rule) | no | **0.80** |
| mentions_dollar_sign | custom code scorer (`@scorer`) | no | **0.71** |
| RetrievalGroundedness | built-in LLM judge | no | **0.50** |
| Correctness | built-in LLM judge | yes | **0.50** |
| RetrievalRelevance | built-in LLM judge | no | **0.42** |
| RetrievalSufficiency | built-in LLM judge | yes | **0.30** |
 
**Reading the results.** Answers are safe and generally on-topic, but **retrieval is the bottleneck**: in most rows the retrieved chunks don't contain everything needed to answer (sufficiency 0.30), which limits correctness (0.50). A release gate is defined in the evaluation notebook (safety 1.0, correctness ≥ 0.7, relevance ≥ 0.8); this baseline does not meet the correctness target yet.
 
**Next improvements to evaluate against this baseline:**
- one chunk per listing (keeps name, location and price together) instead of fixed-size chunks
- hybrid search and a larger `k`, with a re-ranker to keep the context short
- metadata filters for neighbourhood and price extracted from the question
- a larger evaluation set with SME-reviewed expected facts
 
## How to run
 
1. A Databricks workspace with Unity Catalog, Foundation Model APIs and AI Search (Vector Search).
2. Adjust the catalog, schema and endpoint names in `airbnb_config.py`.
3. Install the pinned packages (`%pip install -r requirements.txt` in each notebook, then restart Python).
4. Run the notebooks in order: `01` → `02` → `03` → `04`, then `05` → `06` → `07`, and `08` at any point after `01`.
 
Serving was done through the Model Serving UI from the registered model, with AI Gateway features (usage tracking, inference tables, rate limits) configured on the endpoint.
 
## Tech stack
 
Databricks (Unity Catalog, Delta Lake, AI Search / Vector Search, Model Serving, AI Gateway, Foundation Model APIs, AI Functions) · MLflow 3 (tracing, `mlflow.genai.evaluate`, Prompt Registry, Unity Catalog model registry) · LangChain / LangGraph · PySpark
 
## Data
 
Uses the San Francisco listings from the Databricks Airbnb sample dataset (`databricks_airbnb_sample_data`), derived from Inside Airbnb. No data is included in this repository. Check the dataset's license and attribution terms before reusing it.
 
