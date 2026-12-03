"""Fetch the documents required for the Forecast Checker tool data conversion."""

import logging
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

logger = logging.getLogger(__name__)


def _latest_ground_truth(time_series: pd.DataFrame) -> pd.DataFrame:
    """Keep the last valid row on the newest revision day for each observation."""
    keys = ["location", "target", "target_end_date"]
    selection = time_series[keys].astype("string").apply(lambda column: column.str.strip())
    selection["target_end_date"] = pd.to_datetime(
        selection["target_end_date"], format="mixed", errors="coerce", utc=True
    ).dt.normalize()
    observation = time_series["observation"].astype("string").str.strip()
    # The frontend reads a blank observation as zero and skips non-numeric text.
    valid_observation = pd.to_numeric(
        observation.fillna("").replace("", "0"), errors="coerce"
    ).notna()
    valid = selection["target_end_date"].notna() & valid_observation
    if "as_of" in time_series:
        selection["as_of"] = pd.to_datetime(
            time_series["as_of"].astype("string").str.strip(),
            format="mixed", errors="coerce", utc=True,
        ).dt.normalize()
        valid &= selection["as_of"].notna()
        selection = selection.loc[valid].sort_values("as_of", kind="stable")
    else:
        selection = selection.loc[valid]

    latest = selection.drop_duplicates(keys, keep="last")
    return time_series.loc[latest.index.sort_values()]


def forecastchecker_fetch(hub_path: str, folder_name: str, output_path: str) -> None:
    """
    Export locations and the latest ground truth as CSV for ForecastChecker.
    Read ground truth from the hub's CSV or Parquet file.
    """
    hub = Path(hub_path)
    destination_dir = Path(output_path) / "forecastchecker" / folder_name

    # find locations.csv; require that it is there
    locations_file = hub / "auxiliary-data" / "locations.csv"
    if not locations_file.is_file():
        raise FileNotFoundError(f"Missing required file: {locations_file}")

    # find time-series (.csv or .parquet); require that it is there
    target_dir = hub / "target-data"
    ts_csv = target_dir / "time-series.csv"
    ts_parquet = target_dir / "time-series.parquet"
    if ts_csv.is_file():
        time_series_file = ts_csv
    elif ts_parquet.is_file():
        time_series_file = ts_parquet
    else:
        raise FileNotFoundError(
            f"Missing required time-series file (.csv or .parquet) in: {target_dir}"
        )

    # prepare safe landing at destination
    destination_dir.mkdir(parents=True, exist_ok=True)
    # send locations.csv to destination
    shutil.copy2(locations_file, destination_dir / locations_file.name)

    if time_series_file.suffix == ".parquet":
        time_series = pd.read_parquet(time_series_file)
    else:
        # Read CSV values as text to preserve location codes and other fields.
        time_series = pd.read_csv(time_series_file, dtype=str, keep_default_na=False)

    latest = _latest_ground_truth(time_series)
    with TemporaryDirectory(dir=destination_dir) as temporary:
        temporary_path = Path(temporary) / "time-series.csv"
        latest.to_csv(temporary_path, index=False)
        temporary_path.replace(destination_dir / "time-series.csv")

    # Remove any duplicate left by a previous build after writing the CSV.
    (destination_dir / "time-series.parquet").unlink(missing_ok=True)

    logger.info(
        "Exported %d latest observations from %d rows.", len(latest), len(time_series)
    )
