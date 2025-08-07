import polars

df = polars.read_parquet("data_cache.parquet")

print("=== TIMEZONE INVESTIGATION ===")
print(f"Data type: {df.dtypes[0]}")
print()

# Show raw datetime values
print("=== RAW DATETIME (first 5) ===")
print(df.select("datetime").head(5))
print()

# Convert assuming it's naive UTC, then to PDT
print("=== ASSUMING STORED AS UTC, CONVERT TO PDT ===")
df_utc_to_pdt = df.with_columns(
    polars.col("datetime")
    .dt.replace_time_zone("UTC")
    .dt.convert_time_zone("America/Los_Angeles")
    .alias("datetime_pdt")
)
print(df_utc_to_pdt.select(["datetime", "datetime_pdt"]).head(5))
print()

# Convert assuming it's already in PDT (naive local time)
print("=== ASSUMING STORED AS NAIVE PDT ===")
df_naive_pdt = df.with_columns(
    polars.col("datetime")
    .dt.replace_time_zone("America/Los_Angeles")
    .alias("datetime_pdt")
)
print(df_naive_pdt.select(["datetime", "datetime_pdt"]).head(5))
print()

print("=== TIME RANGE COMPARISON ===")
print("If stored as UTC:")
utc_range = df_utc_to_pdt.select([
    polars.col("datetime_pdt").min().alias("start"),
    polars.col("datetime_pdt").max().alias("end"),
])
print(utc_range)

print("\nIf stored as naive PDT:")
pdt_range = df_naive_pdt.select([
    polars.col("datetime_pdt").min().alias("start"),
    polars.col("datetime_pdt").max().alias("end"),
])
print(pdt_range)
