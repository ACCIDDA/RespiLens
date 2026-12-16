import csv
import datetime
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "scripts"))

from external_data import load_inputs
from forecastchecker_fetch import forecastchecker_fetch
from processors import FlusightDataProcessor, FluMetrocastDataProcessor, RSVDataProcessor, COVIDDataProcessor
from helper import hubverse_df_preprocessor


def test_forecastchecker_exports_latest_valid_ground_truth(tmp_path):
    hub = tmp_path / "hub"
    locations = hub / "auxiliary-data" / "locations.csv"
    locations.parent.mkdir(parents=True)
    locations.write_text("location,location_name\n01,Alabama\n02,Alaska\n")
    original = hub / "target-data" / "time-series.csv"
    original.parent.mkdir()
    original.write_text(
        "location,target,target_end_date,as_of,observation\n"
        "01,hospitalizations,2026-10-03,2026-10-07,12\n"
        "01,hospitalizations,2026-10-03,2026-10-04,8\n"
        "01,hospitalizations,2026-10-03,2026-10-07,14\n"
        "01,hospitalizations,2026-10-03,2026-10-08,invalid\n"
        "01,visits,2026-10-03,2026-10-07,1\n"
        "02,hospitalizations,2026-10-03,2026-10-07,19\n"
        "01,hospitalizations,2026-10-10,2026-10-11,22\n"
    )

    output = tmp_path / "output"
    forecastchecker_fetch(str(hub), "test-hub", str(output))
    exported = output / "forecastchecker" / "test-hub"
    with (exported / "time-series.csv").open(newline="") as csv_file:
        rows = list(csv.reader(csv_file))
    assert rows == [
        ["location", "target", "target_end_date", "as_of", "observation"],
        ["01", "hospitalizations", "2026-10-03", "2026-10-07", "14"],
        ["01", "visits", "2026-10-03", "2026-10-07", "1"],
        ["02", "hospitalizations", "2026-10-03", "2026-10-07", "19"],
        ["01", "hospitalizations", "2026-10-10", "2026-10-11", "22"],
    ]
    assert (exported / "locations.csv").read_bytes() == locations.read_bytes()


def _load_expected(filename: str) -> dict:
    path = Path(__file__).resolve().parent / "samples" / "expected" / filename
    with path.open() as handle:
        return json.load(handle)


def _sanitize(payload: dict) -> dict:
    payload = json.loads(json.dumps(payload))  # deep copy
    metadata = payload.get("metadata", {})
    metadata.pop("last_updated", None)
    return _canonicalize_numbers(payload)


def _canonicalize_numbers(obj):
    if isinstance(obj, dict):
        return {key: _canonicalize_numbers(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_canonicalize_numbers(value) for value in obj]
    if isinstance(obj, float):
        return int(obj) if obj.is_integer() else round(obj, 10)
    return obj


def test_flusight_processor_matches_expected():
    base = Path(__file__).resolve().parent / "samples" / "flusight"
    inputs = load_inputs(
        pathogen="flu",
        data_path=base / "forecast_data.csv",
        target_data_path=base / "target_data.csv",
        locations_data_path=base / "locations.csv",
    )

    processor = FlusightDataProcessor(
        data=inputs.data,
        locations_data=inputs.locations_data,
        target_data=inputs.target_data,
    )

    actual = _sanitize(processor.output_dict["CA_flu.json"])
    expected = _sanitize(_load_expected("CA_flu.json"))
    assert actual == expected

    actual_meta = _sanitize(processor.output_dict["metadata.json"])
    expected_meta = _sanitize(_load_expected("metadata.json"))
    assert actual_meta["models"] == expected_meta["models"]
    assert actual_meta["locations"] == expected_meta["locations"]


@pytest.mark.parametrize("processor_class,suffix", [
    (FlusightDataProcessor, "flu"),
    (RSVDataProcessor, "rsv"),
    (COVIDDataProcessor, "covid19"),
    (FluMetrocastDataProcessor, "flu_metrocast"),
])
@pytest.mark.parametrize("output_type", ["quantile", "pmf", "sample"])
def test_negative_horizons_survive_json_export(processor_class, suffix, output_type):
    reference_date = datetime.date(2026, 10, 7)
    horizons = [-2, -1, 0, 1]
    target = "wk inc flu hosp"
    forecasts = pd.DataFrame([
        {
            "location": "06", "reference_date": reference_date,
            "target": target, "model_id": "test-model",
            **({"horizon": horizon} if output_type != "sample" else {}),
            "output_type": output_type,
            "output_type_id": "stable" if output_type == "pmf" else 0.5,
            "value": 0.8 if output_type == "pmf" else 42,
            "target_end_date": reference_date + datetime.timedelta(days=3 + 7 * horizon),
        }
        for horizon in horizons
    ])
    forecasts = hubverse_df_preprocessor(forecasts, filter_nowcasts=False)
    locations = pd.DataFrame([{
        "location": "06", "abbreviation": "CA", "location_name": "California",
        "original_location_code": "06", "population": 1000,
    }])
    truth = pd.DataFrame([
        {"location": "06", "target": target, "as_of": "2026-10-14",
         "target_end_date": reference_date + datetime.timedelta(days=3 + 7 * horizon),
         "observation": 40}
        for horizon in horizons
    ])

    processor = processor_class(forecasts, locations, truth)
    abbreviation = "06" if processor_class is FluMetrocastDataProcessor else "CA"
    # Exercise the actual JSON representation consumed by the charts.
    payload = json.loads(json.dumps(processor.output_dict[f"{abbreviation}_{suffix}.json"]))
    assert set(payload["metadata"]["hubverse_keys"]["horizons"]) == {str(h) for h in horizons}
    predictions = payload["forecasts"][str(reference_date)][target]["test-model"]["predictions"]
    assert set(predictions) == {str(h) for h in horizons}
    for horizon in horizons:
        prediction = predictions[str(horizon)]
        assert prediction["date"] == str(reference_date + datetime.timedelta(days=3 + 7 * horizon))
        assert prediction["date"] in payload["ground_truth"]["dates"]
        if output_type == "pmf":
            assert prediction["categories"] == ["stable"]
            assert prediction["probabilities"] == [0.8]
        else:
            assert 0.5 in prediction["quantiles"]
            assert prediction["values"] == [42] * len(prediction["quantiles"])


def test_nowcast_filter_remains_optional():
    forecasts = pd.DataFrame({
        "horizon": [-2, -1, 0, 1], "target": ["wk inc flu hosp"] * 4,
        "output_type": ["quantile"] * 4, "output_type_id": [0.5] * 4,
    })
    assert hubverse_df_preprocessor(forecasts, filter_nowcasts=True)["horizon"].tolist() == [0, 1]
    assert hubverse_df_preprocessor(forecasts, filter_nowcasts=False)["horizon"].tolist() == [-2, -1, 0, 1]


@pytest.mark.parametrize("use_tasks", [True, False])
def test_optional_outputs_prefer_quantiles_across_the_model(use_tasks):
    forecasts = pd.DataFrame([
        ("mixed", "2026-11-07", "06", "quantile", "0.1", 80),
        ("mixed", "2026-11-07", "06", "quantile", "0.5", 100),
        ("mixed", "2026-11-07", "06", "quantile", "0.90", 120),
        ("mixed", "2026-11-14", "08", "sample", "draw-1", 200),
        ("mixed", "2026-11-14", "06", "pmf", "stable", 0.8),
        ("sample-only", "2026-11-14", "06", "sample", "draw-1", 10),
        ("sample-only", "2026-11-14", "06", "sample", "draw-2", 30),
    ], columns=["model_id", "reference_date", "location", "output_type", "output_type_id", "value"])
    forecasts["target"] = "wk inc flu hosp"
    forecasts["target_end_date"] = forecasts["reference_date"]
    forecasts["horizon"] = 0
    tasks = {"rounds": [{"model_tasks": [{
        "task_ids": {"target": {"optional": ["wk inc flu hosp"]}},
        "output_type": {"quantile": {"is_required": False}, "sample": {"is_required": False}},
    }]}]}

    processed = hubverse_df_preprocessor(forecasts, tasks=tasks if use_tasks else None)

    native = processed[processed["model_id"] == "mixed"]
    assert set(zip(native["output_type"], native["value"])) == {
        ("quantile", 80), ("quantile", 100), ("quantile", 120), ("pmf", 0.8),
    }
    derived = processed[processed["model_id"] == "sample-only"]
    assert set(derived["output_type"]) == {"quantile"}
    assert dict(zip(derived["output_type_id"], derived["value"])) == {
        0.025: 10.5, 0.1: 12, 0.25: 15, 0.5: 20, 0.75: 25, 0.9: 28, 0.975: 29.5,
    }


@pytest.mark.parametrize("date_format", [str, datetime.date.fromisoformat, pd.Timestamp])
def test_required_output_follows_the_round_and_target(date_format):
    forecasts = pd.DataFrame([
        ("mixed", "2025-11-22", "incidence", "quantile", "0.5", 100),
        ("mixed", "2025-11-22", "incidence", "sample", "draw-1", 200),
        ("sample-only", "2025-11-22", "incidence", "sample", "draw-1", 210),
        ("mixed", "2026-10-24", "incidence", "quantile", "0.5", 300),
        ("mixed", "2026-10-24", "incidence", "sample", "draw-1", 400),
        ("quantile-only", "2026-10-24", "incidence", "quantile", "0.5", 310),
        ("sample-only", "2026-10-24", "ed visits", "sample", "draw-1", 500),
    ], columns=["model_id", "reference_date", "target", "output_type", "output_type_id", "value"])
    forecasts["location"] = "06"
    forecasts["reference_date"] = forecasts["reference_date"].map(date_format)
    forecasts["target_end_date"] = forecasts["reference_date"]
    tasks = {"rounds": [
        {
            "round_id": "reference_date", "round_id_from_variable": True,
            "model_tasks": [{
                "task_ids": {"reference_date": {"optional": [date]}, "target": {"required": ["incidence"]}},
                "output_type": {
                    "quantile": {"is_required": required == "quantile"},
                    "sample": {"is_required": required == "sample"},
                },
            }],
        }
        for date, required in [("2025-11-22", "quantile"), ("2026-10-24", "sample")]
    ]}
    # Only the sample rows derive horizons, so give the historical quantiles their submitted horizon.
    forecasts.loc[forecasts["output_type"] == "quantile", "horizon"] = 0

    processed = hubverse_df_preprocessor(forecasts, tasks=tasks)

    medians = processed[processed["output_type_id"] == 0.5]
    assert set(zip(medians["model_id"], medians["target"], medians["value"])) == {
        ("mixed", "incidence", 100), ("mixed", "incidence", 400), ("sample-only", "ed visits", 500),
    }
    assert set(processed["horizon"]) == {0}


def test_metrocast_exports_complete_deterministic_sample_trajectories():
    reference_date = datetime.date(2026, 10, 31)
    target = "Flu ED visits pct"
    dates = [reference_date, reference_date + datetime.timedelta(weeks=1)]
    samples = pd.DataFrame([
        {
            "location": "denver", "reference_date": reference_date,
            "target": target, "model_id": model, "target_end_date": dates[week],
            "horizon": None, "output_type": "sample", "output_type_id": f"S{sample}",
            "value": offset + sample + week * 0.25,
        }
        for model, offset, count in [("long", 0, 40), ("short", 100, 2)]
        for sample in range(count)
        for week in range(2)
        if (model, sample, week) != ("long", 0, 1)
    ])
    forecasts = hubverse_df_preprocessor(samples, filter_nowcasts=False)
    locations = pd.DataFrame([{
        "location": "denver", "original_location_code": "688",
        "location_name": "Denver, CO", "population": 2973329,
    }])
    truth = pd.DataFrame([{
        "location": "denver", "target": target, "as_of": dates[1],
        "target_end_date": dates[0], "observation": 40,
    }])
    payload = FluMetrocastDataProcessor(forecasts, locations, truth, samples).output_dict["denver_flu_metrocast.json"]
    shuffled = samples.sample(frac=1, random_state=7)
    repeated = FluMetrocastDataProcessor(forecasts, locations, truth, shuffled).output_dict["denver_flu_metrocast.json"]

    overlay = payload["sample_trajectories"]
    assert overlay == repeated["sample_trajectories"]
    models = overlay[reference_date.isoformat()][target]
    assert models["long"]["dates"] == [date.isoformat() for date in dates]
    paths = models["long"]["samples"]
    assert len({tuple(path) for path in paths}) == len(paths) == 30
    assert all(1 <= start < 40 and end == start + 0.25 for start, end in paths)
    assert models["short"]["samples"] == [[100, 100.25], [101, 101.25]]
    first_week = payload["forecasts"][reference_date.isoformat()][target]["long"]["predictions"]["0"]
    assert first_week["values"][first_week["quantiles"].index(0.5)] == 19.5


def test_metrocast_peaks_cover_the_whole_season_of_long_term_samples():
    reference_date = datetime.date(2026, 10, 31)
    target = "Flu ED visits pct"
    seasons = {
        # Long-term model (6 weeks): one season peaks in week 2, the other stays below
        # the week observed before the forecast
        "long": {"S1": [1, 2, 5, 3, 2, 1], "S2": [1, 1, 1, 1, 1, 1]},
        # A 4-week model has no peak forecast
        "short": {"S1": [9, 9, 9, 9]},
    }
    samples = pd.DataFrame([
        {
            "location": "denver", "reference_date": reference_date, "target": target,
            "model_id": model, "target_end_date": reference_date + datetime.timedelta(weeks=week),
            "horizon": None, "output_type": "sample", "output_type_id": sample, "value": value,
        }
        for model, paths in seasons.items()
        for sample, path in paths.items()
        for week, value in enumerate(path)
    ])
    for col in ("location", "model_id", "target"):
        samples[col] = samples[col].astype("category")
    forecasts = hubverse_df_preprocessor(samples, filter_nowcasts=False)
    locations = pd.DataFrame([{
        "location": "denver", "original_location_code": "688",
        "location_name": "Denver, CO", "population": 2973329,
    }])
    observed_week = datetime.date(2026, 10, 24)
    truth = pd.DataFrame([
        # As of the forecast date the week before it was 3; a later revision (unseen then) is 8
        {"location": "denver", "target": target, "as_of": reference_date,
         "target_end_date": observed_week, "observation": 3},
        {"location": "denver", "target": target, "as_of": datetime.date(2026, 11, 14),
         "target_end_date": observed_week, "observation": 8},
    ])
    payload = FluMetrocastDataProcessor(forecasts, locations, truth, samples).output_dict["denver_flu_metrocast.json"]

    peaks = payload["peaks"][reference_date.isoformat()]
    assert set(peaks[f"peak {target}"]) == {"long"}
    size = peaks[f"peak {target}"]["long"]["predictions"]
    assert size["values"][size["quantiles"].index(0.1)] == pytest.approx(3.2)
    assert size["values"][size["quantiles"].index(0.9)] == pytest.approx(4.8)
    assert size["values"][size["quantiles"].index(0.5)] == 4  # median of 5 and the observed 3
    week = peaks[f"peak week {target}"]["long"]["predictions"]
    assert week == {"peak week": ["2026-10-24", "2026-11-14"], "probabilities": [0.5, 0.5]}


@pytest.mark.parametrize("include_current_forecast", [True, False])
def test_metrocast_uses_current_hub_locations(include_current_forecast):
    rows = [
        ("ogden", datetime.date(2026, 10, 7), "retired-model"),
        ("mesa", datetime.date(2025, 11, 12), "old-model"),
    ]
    if include_current_forecast:
        rows.append(("denver", datetime.date(2026, 10, 7), "current-model"))
    forecasts = pd.DataFrame([
        {
            "location": location, "reference_date": reference_date,
            "target": "wk inc flu hosp", "model_id": model,
            "horizon": 0, "output_type": "quantile", "output_type_id": 0.5,
            "value": 42, "target_end_date": datetime.date(2026, 10, 10),
        }
        for location, reference_date, model in rows
    ])
    locations = pd.DataFrame([
        {"location": "denver", "original_location_code": "688",
         "location_name": "Denver, CO", "population": 2973329},
        {"location": "mesa", "original_location_code": "711",
         "location_name": "Mesa, CO", "population": 299744},
    ])
    truth = pd.DataFrame([
        {"location": location, "target": "wk inc flu hosp",
         "as_of": "2026-10-14", "target_end_date": "2026-10-10",
         "observation": 40}
        for location in ["denver", "ogden"]
    ])

    processor = FluMetrocastDataProcessor(forecasts, locations, truth)
    metadata = processor.output_dict["metadata.json"]

    if include_current_forecast:
        assert set(processor.output_dict) == {"metadata.json", "denver_flu_metrocast.json"}
        assert metadata["models"] == ["current-model"]
        assert [loc["abbreviation"] for loc in metadata["locations"]] == ["denver"]
        payload = processor.output_dict["denver_flu_metrocast.json"]
        assert payload["metadata"]["location"] == "688"
        assert payload["metadata"]["population"] == 2973329
        assert payload["ground_truth"] == {
            "dates": ["2026-10-10"], "wk inc flu hosp": [40]
        }
        prediction = payload["forecasts"]["2026-10-07"]["wk inc flu hosp"]["current-model"]
        assert prediction["predictions"]["0"] == {
            "date": "2026-10-10", "quantiles": [0.5], "values": [42]
        }
    else:
        assert set(processor.output_dict) == {"metadata.json"}
        assert metadata["models"] == []
        assert metadata["locations"] == []

    # Filtering does not mutate the caller's forecasts or location table.
    assert "ogden" in set(forecasts["location"])
    assert set(locations["location"]) == {"denver", "mesa"}


def test_nhsn_keeps_weeks_only_in_the_preliminary_data(monkeypatch):
    import nhsn_data_processor as nhsn

    columns = [
        {"fieldName": "jurisdiction", "name": "Geographic aggregation"},
        {"fieldName": "weekendingdate", "name": "Week Ending Date"},
        {"fieldName": "totalconfflunewadm", "name": "Total Influenza Admissions"},
    ]
    weeks = ["2026-12-12", "2026-11-28", "2026-12-05"]

    def rows(data_url, query_params=None):
        kept = weeks if "prelim" in data_url else weeks[1:]
        # Without a column selection, CDC also sends the season
        season = {} if query_params else {"respseason": "2026-2027"}
        return [
            {"jurisdiction": "USA", "weekendingdate": f"{week}T00:00:00.000", "totalconfflunewadm": week[-2:], **season}
            for week in kept
        ]

    class Metadata:
        def json(self):
            return {"columns": columns}

    monkeypatch.setattr(nhsn, "retrieve_data_from_endpoint_aslist", rows)
    monkeypatch.setattr(nhsn.requests, "get", lambda url: Metadata())

    output = nhsn.NHSNDataProcessor("final", "prelim").output_dict["US_nhsn.json"]
    assert output["series"]["dates"] == ["2026-11-28", "2026-12-05"]
    assert output["preliminary_series"]["dates"] == ["2026-11-28", "2026-12-05", "2026-12-12"]
    assert output["preliminary_series"]["Total Influenza Admissions"] == [28, 5, 12]
