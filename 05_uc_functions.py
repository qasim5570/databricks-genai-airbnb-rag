# Databricks notebook source
# MAGIC %sql
# MAGIC CREATE OR REPLACE FUNCTION workspace.airbnb.count_listings(
# MAGIC     neighbourhood_name STRING DEFAULT NULL
# MAGIC         COMMENT 'San Francisco neighbourhood, e.g. "Mission" or "Nob Hill". Leave NULL for all neighbourhoods.',
# MAGIC     room_type_name STRING DEFAULT NULL
# MAGIC         COMMENT 'One of "Entire home/apt", "Private room", "Shared room", "Hotel room". Leave NULL for all room types.',
# MAGIC     max_nightly_price DOUBLE DEFAULT NULL
# MAGIC         COMMENT 'Maximum price per night in USD, inclusive. Leave NULL for no price limit.'
# MAGIC )
# MAGIC RETURNS BIGINT
# MAGIC COMMENT 'Counts San Francisco Airbnb listings, optionally filtered by neighbourhood, room type and maximum nightly price. Use it for "how many" questions. It does not return or recommend specific listings; use the search tool for that.'
# MAGIC RETURN
# MAGIC   SELECT count(*)
# MAGIC   FROM workspace.airbnb.airbnb_listings_silver
# MAGIC   WHERE (neighbourhood_name IS NULL OR lower(neighbourhood) = lower(neighbourhood_name))
# MAGIC     AND (room_type_name     IS NULL OR lower(room_type)     = lower(room_type_name))
# MAGIC     AND (max_nightly_price  IS NULL OR price <= max_nightly_price);

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT workspace.airbnb.count_listings('Mission', NULL, 100);

# COMMAND ----------

# MAGIC %sql
# MAGIC select count(*) from workspace.airbnb.airbnb_listings_silver where neighbourhood = 'Mission' and price <= 100;

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT workspace.airbnb.count_listings();                              -- all listings (the total)
# MAGIC SELECT workspace.airbnb.count_listings('Mission');                     -- one filter
# MAGIC SELECT workspace.airbnb.count_listings('Mission', 'Private room', 100); -- all three

# COMMAND ----------

