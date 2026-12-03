"""RespiLens processor for flu Metrocast Hubverse exports."""

import numpy as np
import pandas as pd

from helper import group_slices, samples_to_peaks
from hub_dataset_processor import HubDataProcessorBase, HubDatasetConfig

SAMPLE_TRAJECTORY_COUNT = 30
SAMPLE_TRAJECTORY_SEED = 2026


class FluMetrocastDataProcessor(HubDataProcessorBase):
    def __init__(
        self,
        data: pd.DataFrame,
        locations_data: pd.DataFrame,
        target_data: pd.DataFrame,
        sample_rows: pd.DataFrame | None = None,
    ):
        config = HubDatasetConfig(
            file_suffix="flu_metrocast",
            dataset_label="flu metrocast forecasts",
            ground_truth_min_date=pd.Timestamp("2024-08-01"),
        )
        # The frontend nests a sub-state location under its state by the ", XX" name suffix
        # (e.g. "NYC" -> "NYC, NY"); states have the code 'All'
        if "state_abb" in locations_data.columns:
            locations_data = locations_data.copy()
            needs_suffix = (locations_data["original_location_code"].astype(str) != "All") \
                & ~locations_data["location_name"].str.contains(",")
            locations_data.loc[needs_suffix, "location_name"] = (
                locations_data.loc[needs_suffix, "location_name"] + ", " + locations_data.loc[needs_suffix, "state_abb"]
            )
        super().__init__(
            data=data,
            locations_data=locations_data,
            target_data=target_data,
            config=config,
            is_metro_cast=True
        )
        if sample_rows is not None and not sample_rows.empty:
            self._add_sample_trajectories(sample_rows)
            self._add_peaks(sample_rows)

    def _add_peaks(self, samples: pd.DataFrame) -> None:
        """Peak size and week of the long-term models, from all their sample seasons
        with the season's observed weeks (see helper.samples_to_peaks)."""
        samples = samples[samples['location'].isin(self.locations_in_this_dump)]
        for location, location_peaks in samples_to_peaks(samples, target_data=self.target_data).items():
            payload = self.output_dict.get(f'{location}_{self.config.file_suffix}.json')
            if payload is not None and location_peaks:
                payload['peaks'] = location_peaks

    def _add_sample_trajectories(self, samples: pd.DataFrame) -> None:
        """Attach up to 30 complete submitted paths per date, target, and model."""
        samples = samples[samples['location'].isin(self.locations_in_this_dump)]
        group_keys = ['location', 'reference_date', 'target', 'model_id']
        # Sample ids and dates as integer codes in their sorted order (each distinct value
        # converted once), so a group's paths are a small array, not a pivot table
        sample_codes = pd.factorize(samples['output_type_id'], sort=True)[0]
        date_codes, dates = pd.factorize(samples['target_end_date'], sort=True)
        iso_dates = [pd.Timestamp(end_date).date().isoformat() for end_date in dates]
        values = samples['value'].to_numpy(dtype=float)
        order, groups = group_slices(samples, group_keys)
        sample_codes, date_codes, values = sample_codes[order], date_codes[order], values[order]
        firsts = samples[group_keys].iloc[order[[start for start, _ in groups]]]

        for (start, end), (location, reference_date, target, model) in zip(
            groups, firsts.itertuples(index=False, name=None)
        ):
            payload = self.output_dict[f'{location}_{self.config.file_suffix}.json']
            date = pd.Timestamp(reference_date).date().isoformat()
            if model not in payload['forecasts'].get(date, {}).get(target, {}):
                continue

            row_ids, row = np.unique(sample_codes[start:end], return_inverse=True)
            column_ids, column = np.unique(date_codes[start:end], return_inverse=True)
            cells = row * len(column_ids) + column
            # The first value given for each sample and week, as pivot_table's 'first'
            given = np.flatnonzero(~np.isnan(values[start:end]))
            cells_given, first = np.unique(cells[given], return_index=True)
            trajectories = np.full(len(row_ids) * len(column_ids), np.nan)
            trajectories[cells_given] = values[start:end][given[first]]
            trajectories = trajectories.reshape(len(row_ids), len(column_ids))
            trajectories = trajectories[np.isfinite(trajectories).all(axis=1)]
            if not len(trajectories):
                continue

            rng = np.random.default_rng(SAMPLE_TRAJECTORY_SEED)
            selected = rng.choice(
                len(trajectories), size=min(SAMPLE_TRAJECTORY_COUNT, len(trajectories)), replace=False,
            )
            by_date = payload.setdefault('sample_trajectories', {}).setdefault(date, {})
            by_date.setdefault(target, {})[model] = {
                'dates': [iso_dates[code] for code in column_ids],
                'samples': [[round(value, 2) for value in path]
                            for path in trajectories[sorted(selected)].tolist()],
            }
