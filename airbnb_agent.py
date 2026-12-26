import mlflow
from databricks_langchain import ChatDatabricks, UCFunctionToolkit
from databricks_langchain.vectorstores import DatabricksVectorSearch
from langchain.agents import create_agent
from langchain_core.tools import tool

from airbnb_config import (AI_INDEX, K, LLM_ENDPOINT, METADATA_COLUMNS, PROMPT_ALIAS, PROMPT_NAME, UC_COUNT_FUNCTION)
from airbnb_formatting import format_docs

mlflow.langchain.autolog()

vector_store = DatabricksVectorSearch(index_name=AI_INDEX, columns=METADATA_COLUMNS)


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


TOOLS = UCFunctionToolkit(function_names=[UC_COUNT_FUNCTION]).tools + [search_listings]


def build_agent(prompt_alias: str = PROMPT_ALIAS):
    prompt = mlflow.genai.load_prompt(f"prompts:/{PROMPT_NAME}@{prompt_alias}")
    llm = ChatDatabricks(endpoint=LLM_ENDPOINT)
    return create_agent(model=llm, tools=TOOLS, system_prompt=prompt.template)


agent = build_agent()