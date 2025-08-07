import argparse
import zoneinfo

import polars as pl


def main():
    parser = argparse.ArgumentParser(
        description="Summarize parquet temperature/humidity data"
    )
    parser.add_argument(
        "--output-tz",
        type=str,
        default="UTC",
        help="Output timezone for datetime display (e.g., 'America/Los_Angeles', 'US/Pacific', 'UTC')",
    )

    args = parser.parse_args()

    # Load the parquet file
    df = pl.read_parquet("data_cache.parquet")

    # Convert datetime to output timezone for display
    if args.output_tz != "UTC":
        try:
            # Validate timezone
            zoneinfo.ZoneInfo(args.output_tz)
            display_df = df.with_columns([
                pl.col("datetime")
                .dt.convert_time_zone(args.output_tz)
                .alias("datetime")
            ])
        except zoneinfo.ZoneInfoNotFoundError:
            print(f"Error: Invalid timezone '{args.output_tz}'")
            print("Examples: 'America/Los_Angeles', 'US/Pacific', 'Europe/London'")
            return
    else:
        display_df = df

    print("=== DATASET OVERVIEW ===")
    print(f"Shape: {df.shape}")
    print(f"Columns: {df.columns}")
    print(f"Data types: {df.dtypes}")
    print()

    print("=== STATISTICAL SUMMARY ===")
    print(display_df.describe())
    print()

    print("=== HEAD AND TAIL ===")
    head_df = display_df.head(3)
    tail_df = display_df.tail(3)
    print(head_df)
    if len(df) > 6:
        print("...")
    print(tail_df)
    print()

    print("=== NULL VALUES ===")
    print(df.null_count())
    print()

    print("=== UNIQUE VALUES PER COLUMN ===")
    for col in df.columns:
        unique_count = df.select(pl.col(col).n_unique()).item()
        print(f"{col}: {unique_count} unique values")
    print()

    print("=== TIME RANGE ===")
    time_stats = display_df.select([
        pl.col("datetime").min().alias("start_time"),
        pl.col("datetime").max().alias("end_time"),
    ])
    print(time_stats)


if __name__ == "__main__":
    main()
