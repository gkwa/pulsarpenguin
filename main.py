import argparse
import pathlib

import polars as pl


def find_csv_file() -> str:
    """Find the most recent CSV file in Downloads."""
    downloads_dir = pathlib.Path.home() / "Downloads"
    csv_files = list(downloads_dir.glob("*ThermoProSensor*.csv"))

    if not csv_files:
        msg = "No ThermoProSensor CSV files found in Downloads"
        raise FileNotFoundError(msg)

    # Get the most recent file
    most_recent = max(csv_files, key=lambda f: f.stat().st_mtime)
    return str(most_recent)


def get_cache_path() -> pathlib.Path:
    """Get the path for the cached parquet file."""
    return pathlib.Path("data_cache.parquet")


def load_data_from_csv(file_path: str, source_timezone: str) -> pl.DataFrame:
    """Load the CSV data file into a Polars DataFrame."""

    # Read the CSV file, skipping the first row which is a comment
    df = pl.read_csv(
        file_path,
        skip_rows=1,  # Skip the timestamp frequency comment
        encoding="utf-8-sig",  # Handle potential BOM
    )

    # Clean column names by removing BOM character
    clean_columns = [col.replace("\ufeff", "") for col in df.columns]
    df.columns = clean_columns

    # Clean the Date column data by removing BOM characters
    df = df.with_columns([pl.col("Date").str.replace_all("\ufeff", "").alias("Date")])

    # Parse the datetime from Date and Time columns in source timezone
    df = df.with_columns([
        pl.concat_str([pl.col("Date"), pl.lit(" "), pl.col("Time")])
        .str.to_datetime("%m/%d/%Y %I:%M %p")
        .dt.replace_time_zone(source_timezone)
        .dt.convert_time_zone("UTC")
        .alias("datetime")
    ])

    # Select and rename columns for clarity
    return df.select([
        "datetime",
        pl.col("Temperature_Fahrenheit").alias("temperature_f"),
        pl.col("Relative_Humidity(%)").alias("humidity_pct"),
    ])


def save_cache(df: pl.DataFrame, cache_path: pathlib.Path) -> None:
    """Save DataFrame to parquet cache file."""
    df.write_parquet(cache_path)


def load_cache(cache_path: pathlib.Path) -> pl.DataFrame:
    """Load DataFrame from parquet cache file."""
    return pl.read_parquet(cache_path)


def load_data(use_cache: bool = True, source_timezone: str = "UTC") -> pl.DataFrame:
    """Load data either from cache or by parsing CSV."""
    cache_path = get_cache_path()

    if use_cache and cache_path.exists():
        try:
            return load_cache(cache_path)
        except Exception:
            pass

    # Load from CSV
    csv_path = find_csv_file()
    df = load_data_from_csv(csv_path, source_timezone)

    # Save to cache
    save_cache(df, cache_path)

    return df


def analyze_data(df: pl.DataFrame) -> None:
    """Perform basic analysis on the temperature and humidity data."""

    # Calculate statistics manually
    df.select([
        pl.col("temperature_f").min().alias("temp_min"),
        pl.col("temperature_f").max().alias("temp_max"),
        pl.col("temperature_f").mean().alias("temp_mean"),
        pl.col("temperature_f").median().alias("temp_median"),
        pl.col("temperature_f").std().alias("temp_std"),
    ])

    df.select([
        pl.col("humidity_pct").min().alias("humidity_min"),
        pl.col("humidity_pct").max().alias("humidity_max"),
        pl.col("humidity_pct").mean().alias("humidity_mean"),
        pl.col("humidity_pct").median().alias("humidity_median"),
        pl.col("humidity_pct").std().alias("humidity_std"),
    ])

    df["temperature_f"].min()
    df["temperature_f"].max()

    df["humidity_pct"].min()
    df["humidity_pct"].max()


def main():
    parser = argparse.ArgumentParser(
        description="Analyze temperature and humidity data"
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="Skip cache and re-parse CSV file"
    )
    parser.add_argument(
        "--timezone",
        type=str,
        default="UTC",
        help="Source timezone for the CSV data (e.g., 'America/Los_Angeles', 'US/Pacific')",
    )
    args = parser.parse_args()

    try:
        # Load data (from cache or CSV based on args)
        use_cache = not args.no_cache
        df = load_data(use_cache=use_cache, source_timezone=args.timezone)
        analyze_data(df)

        # Additional analysis examples

        # Calculate time intervals
        df_with_intervals = df.with_columns([
            pl.col("datetime").diff().alias("time_interval")
        ])

        unique_intervals = df_with_intervals["time_interval"].drop_nulls().unique()

        # Look for trends
        if len(unique_intervals) > 0:
            pass

    except FileNotFoundError:
        pass
    except Exception:
        pass


if __name__ == "__main__":
    main()
