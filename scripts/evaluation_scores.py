"""Score the hubs' forecasts for the forecast pages' Evaluation.

One file per season and target holds the score of every forecast (model, reference date,
horizon, location), so the page can average any timespan or set of models itself. The method is
that of CDC's FluSight evaluation reports: the WIS over all submitted quantiles, also of the log
(of the value plus one) of admissions, against the latest reported values.
"""

import numpy as np
import pandas as pd
import pyarrow.compute as pc

QUANTILES = np.array([0.01, 0.025, *np.arange(5, 100, 5) / 100, 0.975, 0.99])
METROCAST_QUANTILES = np.array([0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975])
MAX_HORIZON = 3
FORECAST = ["model_id", "reference_date", "horizon", "location"]

# By output folder. targets: (name in the file names, multiplier to the displayed unit, also score log values)
HUBS = {
    "flusight": {
        "baseline": "FluSight-baseline",
        "ensemble": "FluSight-ensemble",
        "targets": {"wk inc flu hosp": ("hosp", 1, True), "wk inc flu prop ed visits": ("ed", 100, False)},
        # (season, target, location) CDC leaves out of its report: Iowa's ED visits have data issues
        "excluded": {("2026-2027", "wk inc flu prop ed visits", "19")},
    },
    "rsvforecasthub": {
        "baseline": "RSVHub-baseline",
        "ensemble": "RSVHub-ensemble",
        "targets": {"wk inc rsv hosp": ("hosp", 1, True), "wk inc rsv prop ed visits": ("ed", 100, False)},
    },
    "covid19forecasthub": {
        "baseline": "CovidHub-baseline",
        "ensemble": "CovidHub-ensemble",
        "targets": {"wk inc covid hosp": ("hosp", 1, True), "wk inc covid prop ed visits": ("ed", 100, False)},
    },
    # Quantiles until 2025-26, then samples
    "flumetrocast": {
        "baseline": "epiENGAGE-baseline",
        "ensemble": "epiENGAGE-ensemble_short",
        "past_ensemble": "epiENGAGE-ensemble_mean",
        "long_ensemble": "epiENGAGE-ensemble_long",
        "quantiles": METROCAST_QUANTILES,
        "samples": True,
        "targets": {
            "Flu ED visits pct": ("ed", 1, False),
            "ILI ED visits pct": ("ili", 1, False),
            "Flu hosp admits": ("hosp", 1, True),
        },
    },
}


def _wis(values: np.ndarray, observed: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Weighted interval score: twice the mean quantile loss over the quantile levels."""
    error = values - observed[:, None]
    return (2 * ((error >= 0) - levels) * error).mean(axis=1)


def _bias(values: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """The part of the WIS due to missing the reported value: positive for overprediction,
    negative for underprediction. The rest is the spread (width) of the intervals."""
    error = values - observed[:, None]
    middle = values.shape[1] // 2
    error[:, middle] /= 2
    over = np.maximum(error[:, : middle + 1], 0).sum(axis=1)
    under = np.maximum(-error[:, middle:], 0).sum(axis=1)
    return (over - under) / (middle + 0.5)


def _submitted_quantiles(df: pd.DataFrame, levels: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    """One row per forecast, and its quantiles."""
    level = np.abs(df["output_type_id"].to_numpy(float)[:, None] - levels).argmin(axis=1)
    groups = df.groupby(FORECAST, observed=True)
    values = np.full((groups.ngroups, len(levels)), np.nan)
    values[groups.ngroup().to_numpy(), level] = df["value"].astype(float)
    return groups["target_end_date"].first().reset_index(), values


def _sample_quantiles(df: pd.DataFrame, levels: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    """The same from samples (interpolated like np.quantile)."""
    groups = df.groupby(FORECAST, observed=True)
    group = groups.ngroup().to_numpy()
    value = df["value"].to_numpy(float)[np.lexsort((df["value"], group))]
    size = np.bincount(group)
    position = (np.cumsum(size) - size)[:, None] + (size - 1)[:, None] * levels
    low, high = np.floor(position).astype(int), np.ceil(position).astype(int)
    values = value[low] + (position - low) * (value[high] - value[low])
    return groups["target_end_date"].first().reset_index(), values


def _score(
    forecasts: pd.DataFrame, values: np.ndarray, levels: np.ndarray, observed: pd.Series, scale: float, log: bool,
) -> pd.DataFrame:
    """One row of scores per complete forecast with a reported value."""
    truth = observed.reindex(pd.MultiIndex.from_frame(forecasts[["location", "target_end_date"]])).to_numpy(float)
    keep = ~np.isnan(values).any(axis=1) & ~np.isnan(truth)
    scores, values, truth = forecasts[keep].copy(), values[keep], truth[keep]
    at = {q: values[:, np.abs(levels - q).argmin()] for q in (0.025, 0.25, 0.5, 0.75, 0.975)}
    scores["wis"] = _wis(values, truth, levels) * scale
    scores["bias"] = _bias(values, truth) * scale
    scores["ae"] = np.abs(at[0.5] - truth) * scale
    if log:
        scores["log_wis"] = _wis(np.log1p(values), np.log1p(truth), levels)
    # Bit 1: the 50% interval covers the reported value; bit 2: the 95% interval does
    scores["covered"] = (
        ((at[0.25] <= truth) & (truth <= at[0.75])) + 2 * ((at[0.025] <= truth) & (truth <= at[0.975]))
    )
    return scores


def _compact(value: float) -> float | int | None:
    if value != value:
        return None
    value = float(f"{value:.5g}")
    return int(value) if value.is_integer() else value


def _file(
    scores: pd.DataFrame, submitted: pd.DataFrame, baseline: str, ensemble: str, abbreviations: dict, excluded: list,
) -> dict:
    """Every metric as one flat list over models x dates x horizons x locations, and "unscored": the
    positions in it of the forecasts submitted for weeks without a reported value (yet)."""
    axes = [sorted(scores[column].unique().tolist()) for column in FORECAST]
    every = pd.MultiIndex.from_product(axes, names=FORECAST)
    grid = scores.set_index(FORECAST).reindex(every)
    made = np.unique(every.get_indexer(pd.MultiIndex.from_frame(submitted[FORECAST].astype(scores[FORECAST].dtypes))))
    unscored = made[(made >= 0) & grid["wis"].isna().to_numpy()[made]]
    models, dates, horizons, locations = axes
    return {
        "baseline": baseline, "ensemble": ensemble,
        "models": models, "dates": dates, "horizons": horizons,
        "locations": [abbreviations.get(location, location) for location in locations],
        **{metric: [_compact(value) for value in grid[metric].tolist()]
           for metric in ("wis", "bias", "ae", "covered", "log_wis") if metric in grid},
        "unscored": unscored.tolist(),
        **({"excluded": [abbreviations.get(location, location) for location in excluded]} if excluded else {}),
    }


def _read(hub, output_type: str, targets: dict, last_observed: str) -> pd.DataFrame:
    """The forecasts of weeks already reported; only the rows and columns to score are read."""
    df = hub.to_table(
        columns=["model_id", "reference_date", "target_end_date", "location", "target", "output_type_id", "value"],
        filter=(pc.field("output_type") == output_type) & pc.field("target").isin(list(targets))
        & (pc.field("target_end_date") <= pd.Timestamp(last_observed).date())
        & (pc.field("target_end_date") >= pc.field("reference_date")),
    ).to_pandas(strings_to_categorical=True, date_as_object=False)
    df["horizon"] = ((df["target_end_date"] - df["reference_date"]).dt.days // 7).astype("int16")
    for column in ("reference_date", "target_end_date"):
        df[column] = df[column].dt.strftime("%Y-%m-%d").astype("category")
    return df


def _read_unreported(hub, output_type: str, targets: dict, last_observed: str) -> pd.DataFrame:
    """Which forecasts were submitted by the last reported week for the weeks after it."""
    last = pd.Timestamp(last_observed).date()
    df = hub.to_table(
        columns=["model_id", "reference_date", "target_end_date", "location", "target"],
        filter=(pc.field("output_type") == output_type) & pc.field("target").isin(list(targets))
        & (pc.field("target_end_date") > last) & (pc.field("reference_date") <= last) & pc.field("value").is_valid(),
    ).to_pandas(strings_to_categorical=True, date_as_object=False).drop_duplicates()
    df["horizon"] = ((df["target_end_date"] - df["reference_date"]).dt.days // 7).astype("int16")
    df["reference_date"] = df["reference_date"].dt.strftime("%Y-%m-%d")
    return df


def _season(reference_dates: pd.Series) -> pd.Series:
    """Seasons run from August."""
    return reference_dates.map(
        lambda d: f"{int(d[:4]) - (d[5:7] < '08')}-{int(d[:4]) + (d[5:7] >= '08')}"
    ).astype(str)


def build_evaluation_files(
    folder: str, hub, target_data: pd.DataFrame, locations_data: pd.DataFrame | None = None,
) -> dict[str, dict]:
    """Score files by name, plus evaluation.json: {target: {span: {season: file name}}}, newest season first.

    The "season" span holds the models that submit forecasts beyond 4 weeks, at all their horizons.
    `hub` is a hubdata connection.
    """
    config = HUBS[folder]
    latest = target_data.astype({"as_of": str, "target_end_date": str}).dropna(subset="observation").sort_values("as_of")
    latest = latest.drop_duplicates(["target", "location", "target_end_date"], keep="last")
    last_observed = latest["target_end_date"].max()
    latest = latest.set_index(["target", "location", "target_end_date"])["observation"].astype(float)
    abbreviations = {} if locations_data is None else \
        dict(zip(locations_data["location"].astype(str), locations_data["abbreviation"]))

    sources = [("quantile", config.get("quantiles", QUANTILES), _submitted_quantiles)]
    if config.get("samples"):
        sources.append(("sample", QUANTILES, _sample_quantiles))

    files, index = {}, {}
    for output_type, levels, get_quantiles in sources:
        df = _read(hub, output_type, config["targets"], last_observed)
        if output_type == "quantile":
            df = df[df["horizon"] <= MAX_HORIZON]
        season = _season(df["reference_date"])
        unreported = _read_unreported(hub, output_type, config["targets"], last_observed)
        unreported_season = _season(unreported["reference_date"])
        for (season_name, target), rows in df.groupby([season, "target"], observed=True):
            excluded = [loc for s, t, loc in config.get("excluded", ()) if (s, t) == (season_name, target)]
            rows = rows[~rows["location"].isin(excluded) & rows["value"].notna()]
            if rows.empty or target not in latest.index.levels[0]:
                continue
            key, scale, log = config["targets"][target]
            forecasts, values = get_quantiles(rows, levels)
            scores = _score(forecasts, values, levels, latest.xs(target), scale, log)
            submitted = pd.concat([
                forecasts[~np.isnan(values).any(axis=1)][FORECAST].astype({"reference_date": str}),
                unreported.loc[(unreported_season == season_name) & (unreported["target"] == target), FORECAST],
            ])
            # From their first submission, before any forecast beyond 4 weeks can be scored
            is_long = scores["model_id"].isin(submitted.loc[submitted["horizon"] > MAX_HORIZON, "model_id"].unique())
            long_ensemble = config.get("long_ensemble")
            for span, part, baseline, ensemble in (
                ("4wk", scores[scores["horizon"] <= MAX_HORIZON], config["baseline"], config["ensemble"]),
                # No baseline goes past 4 weeks: scored relative to the long-term ensemble
                ("season", scores[is_long], long_ensemble, long_ensemble),
            ):
                # As CDC does, leave out the dates the hub made no baseline for (a few models submitted anyway)
                part = part[part["reference_date"].isin(
                    submitted.loc[submitted["model_id"] == baseline, "reference_date"]
                )]
                if part.empty:
                    continue
                if ensemble not in set(part["model_id"]):
                    ensemble = config.get("past_ensemble", ensemble)
                name = f"evaluation_{season_name}_{key}{'_season' if span == 'season' else ''}"
                files[f"{name}.json"] = _file(part, submitted, baseline, ensemble, abbreviations, excluded)
                index.setdefault(target, {}).setdefault(span, {})[season_name] = name
        del df
    files["evaluation.json"] = {
        target: {span: dict(sorted(seasons.items(), reverse=True)) for span, seasons in spans.items()}
        for target, spans in index.items()
    }
    return files
