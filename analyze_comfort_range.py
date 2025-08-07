#!/usr/bin/env python3
"""
Analyze sensor data to calculate time spent in optimal temperature and humidity ranges.
"""

import argparse
import datetime
import pathlib
import platform
import re
import subprocess
import typing
import zoneinfo

import dateparser
import dateparser.search
import polars as pl


def get_local_timezone() -> str:
    """Get the local machine's timezone as a proper IANA timezone name."""
    # First try system-specific methods
    system_tz = get_system_timezone()
    if system_tz:
        try:
            zoneinfo.ZoneInfo(system_tz)
            return system_tz
        except zoneinfo.ZoneInfoNotFoundError:
            pass

    # Fallback: try datetime tzinfo
    try:
        tz_info = datetime.datetime.now().astimezone().tzinfo
        if hasattr(tz_info, "key") and tz_info is not None:
            key = getattr(tz_info, "key", None)
            if key:
                return str(key)

        # Try string representation
        tz_str = str(tz_info)
        if tz_str and "tzfile" in tz_str and "/" in tz_str:
            # Extract timezone from tzfile path
            parts = tz_str.split("/")
            if len(parts) >= 2:
                return "/".join(parts[-2:]).rstrip("'>")
    except Exception:
        pass

    # Final fallback: map from offset
    try:
        now = datetime.datetime.now()
        local_offset = now.astimezone().utcoffset()

        if local_offset is None:
            return "UTC"

        offset_hours = int(local_offset.total_seconds() / 3600)

        timezone_map: dict[int, str] = {
            -8: "America/Los_Angeles",  # PST
            -7: "America/Los_Angeles",  # PDT (daylight time)
            -6: "America/Chicago",  # CST/CDT
            -5: "America/New_York",  # EST/EDT
            0: "UTC",
        }

        return timezone_map.get(offset_hours, "UTC")
    except Exception:
        return "UTC"


def format_duration_go_style(duration: datetime.timedelta) -> str:
    """Format duration in Go-style (e.g., '2d4h15m') - seconds omitted for sourdough context."""
    total_seconds = int(duration.total_seconds())
    days = total_seconds // 86400
    hours = (total_seconds % 86400) // 3600
    minutes = (total_seconds % 3600) // 60

    parts = []
    if days > 0:
        parts.append(f"{days}d")
    if hours > 0:
        parts.append(f"{hours}h")
    if minutes > 0:
        parts.append(f"{minutes}m")

    if not parts:  # Less than a minute
        return "0m"

    return "".join(parts)


def get_reference_time(
    time_range_str: str, latest_datetime: datetime.datetime, user_timezone: str
) -> datetime.datetime:
    """Get the appropriate reference time for parsing relative dates."""
    duration_pattern = r"(?:last|past)\s+(\d+)\s+(hours?|days?|weeks?|months?)"
    is_duration_based = re.search(duration_pattern, time_range_str.lower())

    if is_duration_based:
        user_tz = zoneinfo.ZoneInfo(user_timezone)
        return datetime.datetime.now(user_tz)

    if hasattr(latest_datetime, "astimezone"):
        user_tz = zoneinfo.ZoneInfo(user_timezone)
        return latest_datetime.astimezone(user_tz)

    reference_time = latest_datetime.replace(tzinfo=datetime.UTC)
    user_tz = zoneinfo.ZoneInfo(user_timezone)
    return reference_time.astimezone(user_tz)


def parse_range_separators(
    time_range_str: str, reference_time: datetime.datetime, user_timezone: str
) -> tuple[datetime.datetime | None, datetime.datetime | None]:
    """Parse range expressions with separators like 'to', '-', etc."""
    range_separators = [" to ", "-", " - "]

    for sep in range_separators:
        if sep not in time_range_str:
            continue

        parts = time_range_str.split(sep)
        if len(parts) != 2:
            continue

        start_str, end_str = parts[0].strip(), parts[1].strip()

        start_dt = dateparser.parse(
            start_str,
            settings={
                "RELATIVE_BASE": reference_time,
                "TIMEZONE": user_timezone,
                "RETURN_AS_TIMEZONE_AWARE": True,
            },
        )

        end_dt = dateparser.parse(
            end_str,
            settings={
                "RELATIVE_BASE": reference_time,
                "TIMEZONE": user_timezone,
                "RETURN_AS_TIMEZONE_AWARE": True,
            },
        )

        if not start_dt or not end_dt:
            continue

        return start_dt.astimezone(datetime.UTC), end_dt.astimezone(datetime.UTC)

    return None, None


def parse_duration_expression(
    time_range_str: str, reference_time: datetime.datetime
) -> tuple[datetime.datetime | None, datetime.datetime | None]:
    """Parse duration-based expressions like 'last 24 hours', 'past 2 days'."""
    duration_pattern = r"(?:last|past)\s+(\d+)\s+(hours?|days?|weeks?|months?)"
    match = re.search(duration_pattern, time_range_str.lower())

    if not match:
        return None, None

    number = int(match.group(1))
    unit = match.group(2).rstrip("s")

    if unit == "hour":
        delta = datetime.timedelta(hours=number)
    elif unit == "day":
        delta = datetime.timedelta(days=number)
    elif unit == "week":
        delta = datetime.timedelta(weeks=number)
    elif unit == "month":
        delta = datetime.timedelta(days=number * 30)
    else:
        delta = datetime.timedelta(days=1)

    end_dt = reference_time
    start_dt = end_dt - delta

    return start_dt.astimezone(datetime.UTC), end_dt.astimezone(datetime.UTC)


def parse_time_span_expression(
    time_range_str: str, reference_time: datetime.datetime, user_timezone: str
) -> tuple[datetime.datetime | None, datetime.datetime | None]:
    """Parse time span expressions using dateparser search_dates."""
    try:
        results = dateparser.search.search_dates(
            time_range_str,
            settings={
                "RETURN_TIME_SPAN": True,
                "RELATIVE_BASE": reference_time,
                "TIMEZONE": user_timezone,
                "RETURN_AS_TIMEZONE_AWARE": True,
            },
        )

        if not results:
            return None, None

        start_dt: datetime.datetime | None = None
        end_dt: datetime.datetime | None = None

        for result in results:
            text, dt = result
            if "start" in text.lower():
                start_dt = dt
            elif "end" in text.lower():
                end_dt = dt

        if not start_dt or not end_dt:
            return None, None

        return start_dt.astimezone(datetime.UTC), end_dt.astimezone(datetime.UTC)
    except Exception:
        return None, None


def parse_single_relative_expression(
    time_range_str: str, reference_time: datetime.datetime, user_timezone: str
) -> tuple[datetime.datetime | None, datetime.datetime | None]:
    """Parse single relative expressions like 'yesterday', 'last week'."""
    parsed_dt = dateparser.parse(
        time_range_str,
        settings={
            "RELATIVE_BASE": reference_time,
            "TIMEZONE": user_timezone,
            "RETURN_AS_TIMEZONE_AWARE": True,
        },
    )

    if not parsed_dt:
        return None, None

    if parsed_dt.tzinfo is None:
        user_tz = zoneinfo.ZoneInfo(user_timezone)
        parsed_dt = parsed_dt.replace(tzinfo=user_tz)

    if any(word in time_range_str.lower() for word in ["day", "yesterday", "today"]):
        start_dt = parsed_dt.replace(hour=0, minute=0, second=0, microsecond=0)
        end_dt = start_dt + datetime.timedelta(days=1)
        return start_dt.astimezone(datetime.UTC), end_dt.astimezone(datetime.UTC)

    if "week" in time_range_str.lower():
        days_back = parsed_dt.weekday()
        start_dt = parsed_dt - datetime.timedelta(days=days_back)
        start_dt = start_dt.replace(hour=0, minute=0, second=0, microsecond=0)
        end_dt = start_dt + datetime.timedelta(days=7)
        return start_dt.astimezone(datetime.UTC), end_dt.astimezone(datetime.UTC)

    end_dt = parsed_dt
    start_dt = end_dt - datetime.timedelta(days=1)
    return start_dt.astimezone(datetime.UTC), end_dt.astimezone(datetime.UTC)


def parse_time_range(
    time_range_str: str, latest_datetime: datetime.datetime, user_timezone: str
) -> tuple[datetime.datetime | None, datetime.datetime | None]:
    """Parse time range string and return start and end datetimes."""
    if not time_range_str:
        return None, None

    reference_time = get_reference_time(time_range_str, latest_datetime, user_timezone)

    parsing_strategies = [
        lambda: parse_range_separators(time_range_str, reference_time, user_timezone),
        lambda: parse_duration_expression(time_range_str, reference_time),
        lambda: parse_time_span_expression(
            time_range_str, reference_time, user_timezone
        ),
        lambda: parse_single_relative_expression(
            time_range_str, reference_time, user_timezone
        ),
    ]

    for strategy in parsing_strategies:
        start_dt, end_dt = strategy()
        if start_dt and end_dt:
            return start_dt, end_dt

    return None, None


def print_analysis_report(
    args: argparse.Namespace,
    time_range: tuple[typing.Any, typing.Any],
    total_records: int,
    temp_optimal_count: int,
    humidity_optimal_count: int,
    both_optimal_count: int,
    temp_optimal_pct: float,
    humidity_optimal_pct: float,
    both_optimal_pct: float,
    temp_optimal_duration: datetime.timedelta,
    humidity_optimal_duration: datetime.timedelta,
    both_optimal_duration: datetime.timedelta,
    total_duration: datetime.timedelta,
    latest_temp: float,
    latest_humidity: int,
    latest_temp_optimal: bool,
    latest_humidity_optimal: bool,
    latest_both_optimal: bool,
    data_start: typing.Any,
    data_end: typing.Any,
    requested_start: datetime.datetime | None = None,
    requested_end: datetime.datetime | None = None,
) -> None:
    """Print the analysis report using template-like formatting."""

    # Data coverage notice
    data_coverage_notice = ""
    if requested_start and requested_end:
        if data_start > requested_start or data_end < requested_end:
            data_coverage_notice = f"""
⚠️  DATA COVERAGE NOTICE:
   Requested range: {requested_start.strftime("%Y-%m-%d %H:%M:%S %Z")} to {requested_end.strftime("%Y-%m-%d %H:%M:%S %Z")}
   Available data:  {data_start} to {data_end}
   Some requested time period has no data available.
"""

    time_range_filter_line = (
        f"\nTime range filter: {args.time_range}" if args.time_range else ""
    )

    report = f"""
=== OPTIMAL RANGE ANALYSIS ==={data_coverage_notice}
Temperature range: {args.temp_min}°F - {args.temp_max}°F
Humidity range: {args.humidity_min}% - {args.humidity_max}%{time_range_filter_line}
Analysis period ({args.output_tz}): {time_range[0]} to {time_range[1]}
Data available: {data_start} to {data_end}
Total duration: {format_duration_go_style(total_duration)}
Total records: {total_records:,}

=== TIME IN OPTIMAL RANGES ===
Temperature optimal: {temp_optimal_count:,}/{total_records:,} records ({temp_optimal_pct:.1f}%)
  Duration: {format_duration_go_style(temp_optimal_duration)}

Humidity optimal: {humidity_optimal_count:,}/{total_records:,} records ({humidity_optimal_pct:.1f}%)
  Duration: {format_duration_go_style(humidity_optimal_duration)}

Both optimal: {both_optimal_count:,}/{total_records:,} records ({both_optimal_pct:.1f}%)
  Duration: {format_duration_go_style(both_optimal_duration)}

=== CONDITIONS AT END OF PERIOD ===
Temperature: {latest_temp}°F {"✓" if latest_temp_optimal else "✗"}
Humidity: {latest_humidity}% {"✓" if latest_humidity_optimal else "✗"}
Overall: {"✓ OPTIMAL" if latest_both_optimal else "✗ SUBOPTIMAL"}
"""

    print(report)


def get_system_timezone() -> str:
    """Get system timezone using multiple methods."""
    # Method 1: Try reading from /etc/localtime symlink (Linux/macOS)
    try:
        localtime_path = pathlib.Path("/etc/localtime")
        if localtime_path.is_symlink():
            link_target = str(localtime_path.readlink())
            if "/zoneinfo/" in link_target:
                return link_target.rsplit("/zoneinfo/", maxsplit=1)[-1]
    except Exception:
        pass

    # Method 2: Try systemd timedatectl (Linux)
    try:
        if platform.system() == "Linux":
            result = subprocess.run(
                ["timedatectl", "show", "--property=Timezone", "--value"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if result.returncode == 0 and result.stdout.strip():
                return result.stdout.strip()
    except Exception:
        pass

    # Method 3: Try reading /etc/timezone (Debian/Ubuntu)
    try:
        timezone_file = pathlib.Path("/etc/timezone")
        if timezone_file.exists():
            tz = timezone_file.read_text().strip()
            if tz:
                return tz
    except Exception:
        pass

    # Method 4: Try macOS defaults
    try:
        if platform.system() == "Darwin":
            result = subprocess.run(
                [
                    "defaults",
                    "read",
                    "/Library/Preferences/com.apple.timezone.auto",
                    "Active",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if result.returncode == 0:
                result = subprocess.run(
                    ["systemsetup", "-gettimezone"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                if result.returncode == 0 and "Time Zone:" in result.stdout:
                    return result.stdout.split("Time Zone:")[-1].strip()
    except Exception:
        pass

    return ""


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Analyze time spent in optimal temperature and humidity ranges"
    )
    parser.add_argument(
        "parquet_file",
        type=pathlib.Path,
        help="Path to the parquet file containing sensor data",
    )
    parser.add_argument(
        "--temp-min",
        type=float,
        default=68.0,
        help="Minimum optimal temperature in Fahrenheit (default: 68.0)",
    )
    parser.add_argument(
        "--temp-max",
        type=float,
        default=78.0,
        help="Maximum optimal temperature in Fahrenheit (default: 78.0)",
    )
    parser.add_argument(
        "--humidity-min",
        type=float,
        default=40.0,
        help="Minimum optimal humidity percentage (default: 40.0)",
    )
    parser.add_argument(
        "--humidity-max",
        type=float,
        default=60.0,
        help="Maximum optimal humidity percentage (default: 60.0)",
    )
    parser.add_argument(
        "--user-tz",
        type=str,
        help="User's timezone for interpreting time ranges (default: auto-detect from system). Use IANA names like 'America/Los_Angeles', 'America/New_York', etc.",
    )
    parser.add_argument(
        "--output-tz",
        type=str,
        default="UTC",
        help="Output timezone for displaying results (default: UTC)",
    )
    parser.add_argument(
        "--time-range",
        type=str,
        help="Time range to analyze (e.g., 'last day', 'yesterday', 'last week', 'wed-friday', '2025-09-01 to 2025-09-05')",
    )

    args = parser.parse_args()

    # Determine user timezone
    if args.user_tz:
        user_timezone: str = args.user_tz
        print(f"Using specified user timezone: {user_timezone}")
    else:
        user_timezone = get_local_timezone()
        print(f"Auto-detected user timezone: {user_timezone}")

    # Validate user timezone
    try:
        zoneinfo.ZoneInfo(user_timezone)
    except zoneinfo.ZoneInfoNotFoundError:
        print(f"Error: Invalid timezone '{user_timezone}'")
        print(
            "Please use IANA timezone names like 'America/Los_Angeles', 'America/New_York', 'UTC', etc."
        )
        print("Common US timezones:")
        print("  - America/Los_Angeles (Pacific)")
        print("  - America/Chicago (Central)")
        print("  - America/New_York (Eastern)")
        print("  - America/Denver (Mountain)")
        return 1

    if not args.parquet_file.exists():
        print(f"Error: File {args.parquet_file} does not exist")
        return 1

    print(f"Loading data from {args.parquet_file}...")
    df = pl.read_parquet(args.parquet_file)

    # Get the original timezone of the data
    datetime_dtype = df.select(pl.col("datetime")).dtypes[0]
    original_tz: str | None = None
    if hasattr(datetime_dtype, "time_zone"):
        original_tz = getattr(datetime_dtype, "time_zone", None)

    print(f"Data timezone: {original_tz if original_tz else 'naive (assuming UTC)'}")

    if not original_tz:
        print("Assuming naive timestamps are in UTC")
        df = df.with_columns(pl.col("datetime").dt.replace_time_zone("UTC"))
        original_tz = "UTC"

    # Get overall data range
    overall_range = df.select([
        pl.col("datetime").min().alias("data_start"),
        pl.col("datetime").max().alias("data_end"),
    ]).row(0)

    # Convert to output timezone for display if needed
    display_df = df
    if args.output_tz != original_tz:
        display_df = df.with_columns(
            pl.col("datetime").dt.convert_time_zone(args.output_tz)
        )
        print(f"Converting timestamps to {args.output_tz} for display")

        # Also convert overall range for display
        overall_display_range = display_df.select([
            pl.col("datetime").min().alias("data_start"),
            pl.col("datetime").max().alias("data_end"),
        ]).row(0)
    else:
        overall_display_range = overall_range

    latest_datetime_raw = df.select(pl.col("datetime").max()).item()
    latest_datetime: datetime.datetime
    if hasattr(latest_datetime_raw, "to_pydatetime"):
        latest_datetime = latest_datetime_raw.to_pydatetime()  # type: ignore
    else:
        latest_datetime = latest_datetime_raw  # type: ignore

    # Track requested range for data coverage notice
    requested_start: datetime.datetime | None = None
    requested_end: datetime.datetime | None = None

    # Apply time range filter if specified
    if args.time_range:
        start_dt, end_dt = parse_time_range(
            args.time_range, latest_datetime, user_timezone
        )

        if not start_dt or not end_dt:
            print(f"Could not parse time range: {args.time_range}")
            return 1

        # Store requested range for data coverage notice
        requested_start = start_dt.astimezone(zoneinfo.ZoneInfo(args.output_tz))
        requested_end = end_dt.astimezone(zoneinfo.ZoneInfo(args.output_tz))

        print("\nTime range interpretation:")
        print(f"  User timezone: {user_timezone}")
        print(
            f"  Parsed range: {start_dt.astimezone(zoneinfo.ZoneInfo(user_timezone)).strftime('%Y-%m-%d %H:%M:%S %Z')} to {end_dt.astimezone(zoneinfo.ZoneInfo(user_timezone)).strftime('%Y-%m-%d %H:%M:%S %Z')}"
        )
        print(f"  UTC range (for filtering): {start_dt} to {end_dt}")

        df = df.filter(
            (pl.col("datetime") >= start_dt) & (pl.col("datetime") <= end_dt)
        )

        display_df = display_df.filter(
            (
                pl.col("datetime")
                >= start_dt.astimezone(zoneinfo.ZoneInfo(args.output_tz))
            )
            & (
                pl.col("datetime")
                <= end_dt.astimezone(zoneinfo.ZoneInfo(args.output_tz))
            )
        )

        if len(df) == 0:
            print("No data found in the specified time range")
            return 1

    # Calculate optimal range conditions
    df = df.with_columns([
        (
            (pl.col("temperature_f") >= args.temp_min)
            & (pl.col("temperature_f") <= args.temp_max)
        ).alias("temp_optimal"),
        (
            (pl.col("humidity_pct") >= args.humidity_min)
            & (pl.col("humidity_pct") <= args.humidity_max)
        ).alias("humidity_optimal"),
        (
            (
                (pl.col("temperature_f") >= args.temp_min)
                & (pl.col("temperature_f") <= args.temp_max)
            )
            & (
                (pl.col("humidity_pct") >= args.humidity_min)
                & (pl.col("humidity_pct") <= args.humidity_max)
            )
        ).alias("both_optimal"),
    ])

    # Calculate statistics
    total_records = len(df)
    temp_optimal_count: int = df.select(pl.col("temp_optimal").sum()).item()  # type: ignore
    humidity_optimal_count: int = df.select(pl.col("humidity_optimal").sum()).item()  # type: ignore
    both_optimal_count: int = df.select(pl.col("both_optimal").sum()).item()  # type: ignore

    temp_optimal_pct = (temp_optimal_count / total_records) * 100
    humidity_optimal_pct = (humidity_optimal_count / total_records) * 100
    both_optimal_pct = (both_optimal_count / total_records) * 100

    # Get time range from display dataframe for user-friendly output
    time_range = display_df.select([
        pl.col("datetime").min().alias("start_time"),
        pl.col("datetime").max().alias("end_time"),
    ]).row(0)

    # Calculate duration
    total_duration = time_range[1] - time_range[0]
    temp_optimal_duration = total_duration * (temp_optimal_pct / 100)
    humidity_optimal_duration = total_duration * (humidity_optimal_pct / 100)
    both_optimal_duration = total_duration * (both_optimal_pct / 100)

    # Show current conditions (from the filtered dataset)
    latest_record = df.tail(1)
    latest_temp: float = latest_record.select("temperature_f").item()  # type: ignore
    latest_humidity: int = latest_record.select("humidity_pct").item()  # type: ignore
    latest_temp_optimal: bool = latest_record.select("temp_optimal").item()  # type: ignore
    latest_humidity_optimal: bool = latest_record.select("humidity_optimal").item()  # type: ignore
    latest_both_optimal: bool = latest_record.select("both_optimal").item()  # type: ignore

    # Print the report
    print_analysis_report(
        args=args,
        time_range=time_range,
        total_records=total_records,
        temp_optimal_count=temp_optimal_count,
        humidity_optimal_count=humidity_optimal_count,
        both_optimal_count=both_optimal_count,
        temp_optimal_pct=temp_optimal_pct,
        humidity_optimal_pct=humidity_optimal_pct,
        both_optimal_pct=both_optimal_pct,
        temp_optimal_duration=temp_optimal_duration,
        humidity_optimal_duration=humidity_optimal_duration,
        both_optimal_duration=both_optimal_duration,
        total_duration=total_duration,
        latest_temp=latest_temp,
        latest_humidity=latest_humidity,
        latest_temp_optimal=latest_temp_optimal,
        latest_humidity_optimal=latest_humidity_optimal,
        latest_both_optimal=latest_both_optimal,
        data_start=overall_display_range[0],
        data_end=overall_display_range[1],
        requested_start=requested_start,
        requested_end=requested_end,
    )

    return 0


if __name__ == "__main__":
    exit(main())
