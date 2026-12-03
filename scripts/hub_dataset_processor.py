"""
Shared utilities for processing Hubverse forecast datasets into RespiLens JSON.
"""

from dataclasses import dataclass
from typing import Dict, Any, Optional, Tuple
import logging
import datetime

import pandas as pd

from helper import get_location_info, grouped_columns


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HubDatasetConfig:
    """Configuration describing dataset-specific processing details."""

    file_suffix: str
    dataset_label: str
    ground_truth_min_date: Optional[pd.Timestamp] = None
    series_type: str = "projection"
    observation_column: str = "observation"
    drop_output_types: Tuple[str, ...] = ("sample",)


class HubDataProcessorBase:
    """
    Base processor that handles the shared JSON export workflow for Hubverse datasets.

    Subclasses supply dataset-specific configuration via HubDatasetConfig.
    """
    
    def __init__(
        self,
        data: pd.DataFrame,
        locations_data: pd.DataFrame,
        target_data: pd.DataFrame,
        config: HubDatasetConfig,
        is_metro_cast: bool = False
    ) -> None:
        self.output_dict: Dict[str, Dict[str, Any]] = {}
        self.df_data = data
        self.locations_data = locations_data
        self.target_data = target_data
        self.config = config
        self.is_metro_cast = is_metro_cast
        if self.is_metro_cast:
            # The hub's current location table defines which locations we display,
            # even when historical forecasts still contain retired locations.
            self.df_data = self.df_data[
                self.df_data['location'].isin(self.locations_data['location'])
                & (self.df_data['reference_date'] >= datetime.date(2025, 11, 19))
            ].copy()
        self.locations_in_this_dump = set(self.df_data['location'])

        self.logger = logging.getLogger(self.__class__.__name__)
        self.location_dataframes: Dict[str, pd.DataFrame] = {}
        self.ground_truth_dataframes: Dict[str, pd.DataFrame] = {}

        self.logger.info("Building individual %s JSON files...", self.config.dataset_label)
        self._build_outputs()

        metadata_file_contents = self._build_metadata_file(self._build_all_models_list())
        self.output_dict["metadata.json"] = metadata_file_contents
        self.logger.info("Success ✅")

        # Expose a consolidated dictionary of intermediate DataFrames for future exports.
        self.intermediate_dataframes: Dict[str, Any] = {
            "hubverse_raw": self.df_data,
            "locations": self.location_dataframes,
            "ground_truth": self.ground_truth_dataframes,
        }

    def _build_outputs(self) -> None:
        """Create per-location JSON payloads."""
        locations_gbo = self.df_data.groupby("location")
        for loc, loc_df in locations_gbo:
            loc_str = str(loc)
            loc_df = loc_df.copy()
            self.location_dataframes[loc_str] = loc_df

            if self.is_metro_cast:
                location_abbreviation = loc_df['location'].iloc[0]
            else:
                location_abbreviation = get_location_info(
                    location_data=self.locations_data, location=loc_str, value_needed="abbreviation"
                )
            file_name = f"{location_abbreviation}_{self.config.file_suffix}.json"

            ground_truth_df = self._prepare_ground_truth_df(location=loc_str)
            self.ground_truth_dataframes[loc_str] = ground_truth_df.copy()

            metadata = self._build_metadata_key(df=loc_df)
            ground_truth = self._format_ground_truth_output(ground_truth_df=ground_truth_df)
            forecasts, peaks = self._build_forecasts_key(df=loc_df)

            if peaks is None:
                self.output_dict[file_name] = {
                    "metadata": metadata,
                    "ground_truth": ground_truth,
                    "forecasts": forecasts,
                }
            else:
                self.output_dict[file_name] = {
                    "metadata": metadata,
                    "ground_truth": ground_truth,
                    "forecasts": forecasts,
                    "peaks": peaks,
                }

    def _build_metadata_key(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Build metadata section of an individual JSON file."""
        location = str(df["location"].iloc[0])
        if self.is_metro_cast: # location.csv slightly different for MetroCast, requires different metadata building
            metadata = {
                "location": get_location_info(
                    self.locations_data, location=location, value_needed="original_location_code"
                ),
                "abbreviation": location,
                "location_name": get_location_info(
                    self.locations_data, location=location, value_needed="location_name"
                ),
                "population": get_location_info(
                    self.locations_data, location=location, value_needed="population"
                ),
                "dataset": self.config.dataset_label,
                "series_type": self.config.series_type,
                "hubverse_keys": {
                    "models": self._build_available_models_list(df=df),
                    "targets": list(dict.fromkeys(df["target"])),
                    "horizons": [str(h) for h in pd.unique(df["horizon"])],
                    "output_types": [
                        item for item in pd.unique(df["output_type"]) if item not in self.config.drop_output_types
                    ],
                },
            }
        else:
            metadata = {
                "location": location,
                "abbreviation": get_location_info(
                    self.locations_data, location=location, value_needed="abbreviation"
                ),
                "location_name": get_location_info(
                    self.locations_data, location=location, value_needed="location_name"
                ),
                "population": get_location_info(
                    self.locations_data, location=location, value_needed="population"
                ),
                "dataset": self.config.dataset_label,
                "series_type": self.config.series_type,
                "hubverse_keys": {
                    "models": self._build_available_models_list(df=df),
                    "targets": list(dict.fromkeys(df["target"])),
                    "horizons": [str(h) for h in pd.unique(df["horizon"])],
                    "output_types": [
                        item for item in pd.unique(df["output_type"]) if item not in self.config.drop_output_types
                    ],
                },
            }
        return metadata

    def _prepare_ground_truth_df(self, location: str) -> pd.DataFrame:
        """Filter and prepare ground truth observations for a location for ALL targets."""
        filtered = self.target_data[self.target_data["location"] == location].copy()

        if "target" not in filtered.columns:
            if self.config.ground_truth_value_key:
                filtered["target"] = self.config.ground_truth_value_key
            else:
                raise KeyError(
                    "A 'target' column is missing from the ground truth data, and no "
                    "'ground_truth_value_key' is configured to serve as a default."
                )

        if filtered.empty:
            return filtered

        date_col = "target_end_date"
        
        filtered["as_of"] = pd.to_datetime(filtered["as_of"])
        filtered[date_col] = pd.to_datetime(filtered[date_col])
        filtered.sort_values("as_of", inplace=True)
        filtered.dropna(subset=[self.config.observation_column], inplace=True)
        filtered.drop_duplicates(subset=[date_col, "target"], keep="last", inplace=True)

        if self.config.ground_truth_min_date is not None:
            min_date = self.config.ground_truth_min_date
            if not isinstance(min_date, pd.Timestamp):
                min_date = pd.Timestamp(min_date)
            filtered = filtered[filtered[date_col] >= min_date]

        filtered.sort_values(date_col, inplace=True)
        return filtered

    def _format_ground_truth_output(self, ground_truth_df: pd.DataFrame) -> Dict[str, Any]:
        """Format ground truth DataFrame as a multi-target JSON-ready dictionary."""
        if ground_truth_df.empty:
            return {"dates": []}

        date_col = "target_end_date"
        pivot_truth = ground_truth_df.pivot(
            index=date_col, 
            columns="target", 
            values=self.config.observation_column
        )
        pivot_truth.sort_index(inplace=True)

        ground_truth = {
            "dates": pivot_truth.index.strftime('%Y-%m-%d').tolist()
        }
        for target_column in pivot_truth.columns:
            values_list = pivot_truth[target_column].tolist()
            ground_truth[target_column] = [None if pd.isna(v) else v for v in values_list]

        return ground_truth
    

    def _build_peaks_key(self, peaks_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Build the `peaks` key of RespiLens JSON for hubs that participate in:
            - peak inc flu hosp
            - peak week inc flu hosp
        targets
        """
        peaks: Dict[str, Any] = {}
        for target, kind, x_key, y_key in (
            ("peak inc flu hosp", "quantile", "quantiles", "values"),
            ("peak week inc flu hosp", "pmf", "peak week", "probabilities"),
        ):
            columns, groups = grouped_columns(
                peaks_df[peaks_df["target"] == target], ["reference_date", "model_id"],
                ["reference_date", "model_id", "output_type_id", "value"],
            )
            for start, end in groups:
                reference_date = str(columns["reference_date"][start])
                model = str(columns["model_id"][start])
                model_dict = peaks.setdefault(reference_date, {}).setdefault(target, {}).setdefault(model, {})
                model_dict["type"] = kind
                predictions_dict = model_dict.setdefault("predictions", {})
                predictions_dict[x_key] = columns["output_type_id"][start:end]
                predictions_dict[y_key] = columns["value"][start:end]

        return peaks


    def _build_forecasts_key(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Build the forecasts section of an individual JSON file."""
        forecasts: Dict[str, Any] = {}

        # Peak targets go to their own key
        is_peak = df["target"].isin({"peak inc flu hosp", "peak week inc flu hosp"})
        standard_forecasts_df = df[~is_peak & ~df["output_type"].isin(self.config.drop_output_types)]

        columns, groups = grouped_columns(
            standard_forecasts_df,
            ["reference_date", "target", "model_id", "horizon", "output_type"],
            ["reference_date", "target", "model_id", "horizon", "output_type",
             "target_end_date", "output_type_id", "value"],
        )
        labels = {"quantile": ("quantiles", "values"), "pmf": ("categories", "probabilities")}
        for start, end in groups:
            output_type = columns["output_type"][start]
            if output_type not in labels:
                raise ValueError(
                    "`output_type` of input data must either be 'quantile' or 'pmf', "
                    f"received '{output_type}'"
                )
            x_key, y_key = labels[output_type]
            reference_date = str(columns["reference_date"][start])
            target = str(columns["target"][start])
            model = str(columns["model_id"][start])
            horizon = str(columns["horizon"][start])

            model_dict = forecasts.setdefault(reference_date, {}).setdefault(target, {}).setdefault(model, {})
            model_dict["type"] = output_type
            model_dict.setdefault("predictions", {})[horizon] = {
                "date": str(columns["target_end_date"][start]),
                x_key: columns["output_type_id"][start:end],
                y_key: columns["value"][start:end],
            }

        peaks = self._build_peaks_key(peaks_df=df[is_peak]) if is_peak.any() else None
        return forecasts, peaks

    def _build_available_models_list(self, df: pd.DataFrame) -> list:
        """Build list of models available for a specific location."""
        unique_models_from_loc_df = dict.fromkeys(df["model_id"])
        return [str(model) for model in unique_models_from_loc_df.keys()]

    def _build_all_models_list(self) -> list:
        """Build list of all models seen across the dataset."""
        unique_models_from_primary_df = dict.fromkeys(self.df_data["model_id"])
        return [str(model) for model in unique_models_from_primary_df.keys()]

    def _build_metadata_file(self, all_models: list[str]) -> Dict[str, Any]:
        """Build dataset-level metadata.json contents."""
        metadata_file_contents = {
            "last_updated": pd.Timestamp.now(tz='UTC').strftime("%Y-%m-%dT%H:%M:%SZ"),
            "models": sorted(all_models),
            "locations": [],
        }
        filtered_locations_data = self.locations_data[self.locations_data['location'].isin(self.locations_in_this_dump)]
        if self.is_metro_cast: # different building for metrocast (stems from locations.csv structure)
            for _, row in filtered_locations_data.iterrows():
                file_name = str(row["location"]) + "_flu_metrocast.json"
                location_info = {
                    "location": self.output_dict[file_name]["metadata"]["location"],
                    "abbreviation": str(row["location"]),
                    "location_name": str(row["location_name"]),
                    "population": None if row["population"] is None else float(row["population"]),
                }
                metadata_file_contents["locations"].append(location_info)
        else:
            for _, row in filtered_locations_data.iterrows():
                location_info = {
                    "location": str(row["location"]),
                    "abbreviation": str(row["abbreviation"]),
                    "location_name": str(row["location_name"]),
                    "population": None if row["population"] is None else float(row["population"]),
                }
                metadata_file_contents["locations"].append(location_info)

        return metadata_file_contents
