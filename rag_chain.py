import mlflow
from mlflow.pyfunc import PythonModel
from databricks_langchain import ChatDatabricks
from databricks_langchain.vectorstores import DatabricksVectorSearch
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from airbnb_config import AI_INDEX, LLM_ENDPOINT, K
from airbnb_formatting import format_docs

mlflow.langchain.autolog()

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You recommend Airbnb listings using only the context below.\n"
     "Recommend up to 3. For each, give:\n"
     "- Name — Neighbourhood — Price\n"
     "- A one-sentence description of why it fits the request\n"
     "If nothing in the context fits, say so. Never invent a listing.\n\n"
     "Context:\n{context}"),
    ("human", "{question}"),
])


def build_chain(k: int = K):
    vector_store = DatabricksVectorSearch(
        index_name=AI_INDEX,
        columns=["chunk_id", "name", "neighbourhood", "price"],
    )
    retriever = vector_store.as_retriever(search_kwargs={"k": k})
    llm = ChatDatabricks(endpoint=LLM_ENDPOINT)
    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | PROMPT
        | llm
        | StrOutputParser()
    )


class AirbnbRAGModel(PythonModel):
    def load_context(self, context):
        self.chain = build_chain()

    def predict(self, context, model_input, params=None):
        questions = model_input["question"].tolist()
        return [self.chain.invoke(q) for q in questions]


mlflow.models.set_model(AirbnbRAGModel())