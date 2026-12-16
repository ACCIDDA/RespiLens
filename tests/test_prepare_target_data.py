import datetime
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_target_data import prepare


def series(as_of):
    return pd.DataFrame({"as_of": [as_of], "target_end_date": ["2026-12-05"], "location": ["01"], "observation": [3.0]})


@pytest.mark.parametrize("csv_as_of, kept", [
    ("2026-12-09", "time-series.parquet"),
    ("2026-12-16", "time-series.parquet"),
    ("2026-12-23", "time-series.csv"),
])
def test_keeps_the_newest_time_series(tmp_path, csv_as_of, kept):
    target_data = tmp_path / "target-data"
    target_data.mkdir()
    series(csv_as_of).to_csv(target_data / "time-series.csv", index=False)
    series("2026-12-16").to_parquet(target_data / "time-series.parquet", index=False)
    prepare(tmp_path)
    assert [path.name for path in target_data.iterdir()] == [kept]


def test_stores_text_dates_as_dates(tmp_path):
    target_data = tmp_path / "target-data"
    target_data.mkdir()
    series("2026-12-16").to_parquet(target_data / "time-series.parquet", index=False)
    prepare(tmp_path)
    assert pq.read_table(target_data / "time-series.parquet").to_pylist() == [{
        "as_of": datetime.date(2026, 12, 16), "target_end_date": datetime.date(2026, 12, 5),
        "location": "01", "observation": 3.0,
    }]


def test_leaves_a_lone_csv_alone(tmp_path):
    target_data = tmp_path / "target-data"
    target_data.mkdir()
    series("2026-12-16").to_csv(target_data / "time-series.csv", index=False)
    before = (target_data / "time-series.csv").read_bytes()
    prepare(tmp_path)
    assert (target_data / "time-series.csv").read_bytes() == before
