# Databricks notebook source
# MAGIC %pip install -U databricks-langchain
# MAGIC
# MAGIC %restart_python

# COMMAND ----------

from airbnb_config import AI_INDEX
from databricks_langchain.vectorstores import DatabricksVectorSearch
from databricks_langchain import ChatDatabricks
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# COMMAND ----------

# MAGIC %md
# MAGIC ### Wrapping the Retriever through LangChain

# COMMAND ----------

vector_store = DatabricksVectorSearch(
    index_name=AI_INDEX,
    columns=["chunk_id", "name", "neighbourhood", "price"]
)

retriever = vector_store.as_retriever(
    search_kwargs={"k": 5}
)
docs = retriever.invoke("quiet place good for families")

for d in docs:
    print(d.metadata, "\n", d.page_content[:150], "\n")

# COMMAND ----------

def format_docs(docs) -> str:
    entries = []
    for i, d in enumerate(docs, start=1):
        name = d.metadata.get("name", "Unknown listing")
        price = d.metadata.get("price")
        price_text = f"${price:.0f}" if price is not None else "price not listed"
        entries.append(f"[{i}] {name} — {price_text}\n{d.page_content}")
    return "\n\n---\n\n".join(entries)

# COMMAND ----------

print(format_docs(docs))

# COMMAND ----------

isinstance(retriever, Runnable)         # True
# isinstance(retriever.invoke, Runnable)
# isinstance(format_docs, Runnable)

# COMMAND ----------

print(docs[0].metadata)

# COMMAND ----------

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You recommend Airbnb listings using only the context below.\n"
     "Recommend up to 3. For each, give:\n"
     "- Name — Neighbourhood — Price\n"
     "- A one-sentence description of why it fits the request\n"
     "If nothing in the context fits, say so. Never invent a listing.\n\n"
     "Context:\n{context}"),
    ("human", "{question}"),
])

question = "a quiet place for families"
context = (retriever | format_docs).invoke(question)

prompt.invoke({"question": question, "context": context})
# prompt.invoke({"question": "a quiet place for families", "context": retriever | format_docs})

# COMMAND ----------

llm = ChatDatabricks(endpoint="databricks-meta-llama-3-3-70b-instruct")

reply = llm.invoke(prompt.invoke({"question": question, "context": context}))
print(reply)

# COMMAND ----------

questions = [
    "a quiet place for families",
    "Best pizza recipe",
    "Quiet family place under $200",
    "Apartment near Lafayette Park"]


chain = (
    {"context": retriever | format_docs,
     "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

answers = chain.batch(questions)

for q, a in zip(questions, answers):
    print(f"Q: {q}\nA: {a}\n{'-' * 60}")

# COMMAND ----------

