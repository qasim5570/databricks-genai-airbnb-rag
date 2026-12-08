# Databricks notebook source
# MAGIC %pip install -q -U langchain-text-splitters
# MAGIC %pip install databricks-ai-search
# MAGIC
# MAGIC %restart_python

# COMMAND ----------

# MAGIC %sql
# MAGIC select current_user(), current_catalog(), current_schema();

# COMMAND ----------

# MAGIC %sql
# MAGIC use catalog workspace;
# MAGIC use schema genai_course;

# COMMAND ----------

from airbnb_config import *

from pyspark.sql import functions as F
from pyspark.sql.functions import current_timestamp
from pyspark.sql.functions import length
from langchain_text_splitters import RecursiveCharacterTextSplitter
import pandas as pd
from pyspark.sql import functions as F
from pyspark.sql.types import ArrayType, StringType

# COMMAND ----------

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")

# COMMAND ----------

df = (
    spark.read.format("csv")
    .option("header", True)
    .option("inferSchema", True)
    .option("multiline", True)
    .option("escape", "\"")
    .load("/Volumes/databricks_airbnb_sample_data/v01/sf-listings/sf-airbnb.csv")
    .withColumn("ingestion_time", current_timestamp())
)
display(df)

# COMMAND ----------

df.write.mode("overwrite").saveAsTable(RAW_TABLE)

# COMMAND ----------

def clean_text(col):
    """Strip HTML tags and collapse whitespace."""
    no_html = F.regexp_replace(col, r"<[^>]+>", " ")
    return F.trim(F.regexp_replace(no_html, r"\s+", " "))

silver_df = (
    spark.table(RAW_TABLE)
    .filter(F.col("id").isNotNull())
    .select(
        F.col("id").cast("string").alias("listing_id"),
        clean_text(F.col("name")).alias("name"),
        clean_text(F.col("description")).alias("description"),
        clean_text(F.col("neighborhood_overview")).alias("neighborhood_overview"),
        F.col("neighbourhood_cleansed").alias("neighbourhood"),
        F.col("room_type"),
        F.regexp_replace("price", r"[$,]", "").cast("double").alias("price"),
    )
    .dropDuplicates(["listing_id"])
)

silver_df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(SILVER_TABLE)
display(spark.table(SILVER_TABLE))

# COMMAND ----------

text_cols = [f.name for f in df.schema.fields if f.dataType.simpleString() == "string"]

display(df.select([length(c).alias(f"{c}_length") for c in text_cols]))

# COMMAND ----------

# Checking for any HTML tags in the Description column
# from pyspark.sql.functions import col, regexp_extract

# HTML tags look like <tag ...> or </tag>
html_pattern = "<[^>]+>"

html_rows = df.filter(col("description").rlike(html_pattern))

print(f"Total rows: {df.count()}")
print(f"Rows with HTML tags in 'description': {html_rows.count()}")

# Show an example tag found in each matching row
if html_rows.count() > 0:
    display(
        html_rows.select(
            "id",
            regexp_extract(col("description"), html_pattern, 0).alias("example_html_tag"),
            col("description").substr(1, 200).alias("description_preview"),
        )
    )


# COMMAND ----------

# MAGIC %sql
# MAGIC select * from airbnb_listings_raw;

# COMMAND ----------

df.createOrReplaceTempView("vw_airbnb_listings")

spark.sql(f"""
          CREATE OR REPLACE TABLE workspace.genai_course.airbnb_listings AS
          SELECT * FROM vw_airbnb_listings;
          """)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Chunking using LangChain

# COMMAND ----------

from langchain_text_splitters import RecursiveCharacterTextSplitter


text_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=0)
texts = text_splitter.split_text(df["description"].collect()[0])

# COMMAND ----------

# MAGIC %md
# MAGIC dfad
# MAGIC
# MAGIC

# COMMAND ----------

@F.pandas_udf(ArrayType(StringType()))
def split_text_udf(s: pd.Series) -> pd.Series:
  # Instantiate inside the UDF so each worker/batch gets a clean splitter object
  splitter = RecursiveCharacterTextSplitter(
      chunk_size=500,
      chunk_overlap=50,
      separators=["\n\n", "\n", " ", ""],
  )

  def _split_one(val):
    if pd.isna(val) or not str(val).strip():
      return []
    return [c.strip() for c in splitter.split_text(str(val)) if c.strip()]

  return s.apply(_split_one)

listings = spark.table(SILVER_TABLE)


# The text to chunk: name + description + neighbourhood overview (concat_ws skips nulls)
body = F.concat_ws("\n\n", "name", "description", "neighborhood_overview")

# Contextual header, prefixed to EVERY chunk so each vector carries its listing's context
header = F.concat_ws(" | ",
    F.concat(F.lit("Listing: "), F.col("name")),
    F.concat(F.lit("Neighbourhood: "), F.col("neighbourhood")),
    F.concat(F.lit("Room type: "), F.col("room_type")),
)

chunks_df = (
    listings
    .withColumn("header", header)
    .withColumn("pieces", split_text_udf(body))
    .select("*", F.posexplode("pieces").alias("pos", "piece"))
    .select(
        F.concat_ws("_", "listing_id", "pos").alias("chunk_id"),
        "listing_id",
        F.lit("description").alias("source_type"),
        F.concat_ws("\n", "header", "piece").alias("chunk"),
        "name", "neighbourhood", "room_type", "price",
    )
)


chunks_df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(CHUNK_TABLE)
display(spark.table(CHUNK_TABLE))


"""
New update: the house next door is under construction and there is the possibility of noise from 7am - 5pm. Our rates are discounted during this time period. Our bright garden unit overlooks a grassy backyard area with fruit trees and native plants. It is an oasis in a big city. The apartment comfortably fits a couple or small family. It is located on a cul de sac street that ends at lovely Duboce Park. Newly remodeled, modern, and bright garden unit in historic Victorian home.  `

*New fixtures and finishes. *Organic cotton sheets and towels. *Zero VOC and non-toxic Yolo paint. *Organic and fair-trade teas, fresh local ground coffee. *Local art on walls. *Sofa bed and Queen bed are in the same room. More of a petite apartment with a separate room for dining and kitchen. *Full access to patio and backyard (shared with us and our dog who live upstairs) *Beautiful garden with fruit trees, native plants and lawn *Washer and dryer

*Children's toys *Charcoal grill A family of 4 lives upstairs 
"""

# COMMAND ----------

spark.sql(f"ALTER TABLE {CHUNK_TABLE} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")

# COMMAND ----------

# MAGIC %md
# MAGIC The column `host_about` needs to be part of the index since a customer might be interested in the profession, hence the etiquettes of a person, or the number of family members or to estimate the kind of family. But names are not required and could be masked.
# MAGIC
# MAGIC **To be done later**

# COMMAND ----------

texts

# COMMAND ----------

df.describe()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Wrapping the Retriever through LangChain

# COMMAND ----------

from databricks_langchain.vectorstores import DatabricksVectorSearch

vector_store = DatabricksVectorSearch(
    index_name=AI_INDEX,
    columns=["chunk_id", "name", "neighbourhood", "price"]
)


retriever = vector_store.as_retriever(
    search_type="hybrid",
    search_kwargs={"k": 5}
)
docs = retriever.invoke("quiet place for good families")

for d in docs:
    print(d.metadata, "\n", d.page_content[:150], "\n")

# COMMAND ----------

from pyspark.sql.functions import length

# 1. Sample DataFrame
data = [("Garden Unit", "San Francisco", 2), ("Loft", "SF", 4), ("Suite", None, 1)]
df = spark.createDataFrame(data, ["name", "city", "guests"])

display(df)

# COMMAND ----------

