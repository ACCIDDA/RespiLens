"""Make each cloned hub's time-series target data readable by hubdata.

hubdata refuses a hub with both time-series.csv and time-series.parquet, and a Parquet file
whose dates are text. Keep the file with the newest as_of (the Parquet one when equal), and
store its dates as dates. Changes only the clones; hubs that need neither are left alone.
"""

import argparse
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv
import pyarrow.parquet as pq

DATE_COLUMNS = ("as_of", "target_end_date")


def newest_as_of(path: Path) -> str:
    if path.suffix == ".parquet":
        column = pq.read_table(path, columns=["as_of"])["as_of"]
    else:
        options = pa.csv.ConvertOptions(include_columns=["as_of"], column_types={"as_of": pa.string()})
        column = pa.csv.read_csv(path, convert_options=options)["as_of"]
    return str(pc.max(column).as_py())[:10]


def prepare(hub: Path) -> None:
    csv = hub / "target-data" / "time-series.csv"
    parquet = hub / "target-data" / "time-series.parquet"
    if not parquet.is_file():
        return
    if csv.is_file():
        stale = csv if newest_as_of(parquet) >= newest_as_of(csv) else parquet
        stale.unlink()
        print(f"{hub.name}: ignoring the older {stale.name}")
        if stale == parquet:
            return

    schema = pq.read_schema(parquet)
    text_dates = [
        name for name in DATE_COLUMNS
        if name in schema.names
        and (pa.types.is_string(schema.field(name).type) or pa.types.is_large_string(schema.field(name).type))
    ]
    if text_dates:
        table = pq.read_table(parquet)
        for name in text_dates:
            dates = table[name].cast(pa.timestamp("s")).cast(pa.date32())
            table = table.set_column(table.schema.get_field_index(name), name, dates)
        pq.write_table(table, parquet)
        print(f"{hub.name}: stored {', '.join(text_dates)} as dates")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("hubs", nargs="+", type=Path, help="Paths of the cloned hubs")
    for hub_path in parser.parse_args().hubs:
        prepare(hub_path)
