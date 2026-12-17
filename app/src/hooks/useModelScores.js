import { useMemo } from "react";
import {
  evaluateModels,
  getTargetWeeks,
  selectForecasts,
} from "../utils/evaluation";
import {
  getSeasonKeyFromStartYear,
  getSeasonStartYear,
} from "../utils/forecastSeasons";
import { useEvaluationFile } from "./useEvaluationFile";
import { useView } from "./useView";

/**
 * The scores of a forecast page's models, as its Evaluation first shows them:
 * over the season of the first selected date (the latest one scored if it has none), at the
 * page's location (all states for the US).
 * @param {boolean} isAvailable - Whether to look for scores at all
 * @param {"season"|"8"|"selected"} period - That whole season, the forecasts of its last 8 weeks scored, or the selected dates
 * @param {boolean} isNeeded - Whether to load them: the files are large
 * @returns {{hasScores: boolean, rows: Object[]|null, season: string|undefined, scoredDates: string[], places: string, error: Error|undefined}}
 */
export const useModelScores = ({
  isAvailable,
  isNeeded,
  target,
  selectedDates,
  period,
  minSubmitted,
}) => {
  const { currentDataset, selectedLocation } = useView();
  const folder = currentDataset?.dataPath;
  const { file: index } = useEvaluationFile(
    folder,
    isAvailable && "evaluation",
  );
  // MetroCast's long-term models too are scored on their first 4 weeks
  const files = index?.[target]?.["4wk"] || {};
  const date = selectedDates[0];
  const dateSeason =
    date && getSeasonKeyFromStartYear(getSeasonStartYear(date));
  const season = files[dateSeason] ? dateSeason : Object.keys(files)[0];
  const { file, error } = useEvaluationFile(folder, isNeeded && files[season]);

  const scoredDates = useMemo(() => {
    if (!file) return [];
    if (period === "selected")
      return file.dates.filter((scored) => selectedDates.includes(scored));
    // Target weeks, not forecast dates
    return period === "8" ? getTargetWeeks(file).slice(-8) : file.dates;
  }, [file, period, selectedDates]);
  const rows = useMemo(
    () =>
      file
        ? evaluateModels(
            selectForecasts(file, {
              from: file.dates[0],
              to: file.dates.at(-1),
              [period === "8" ? "weeks" : "only"]: scoredDates,
              horizon: null,
              location: selectedLocation === "US" ? null : selectedLocation,
              minSubmitted,
            }),
          )
        : null,
    [file, selectedLocation, minSubmitted, scoredDates, period],
  );
  return {
    hasScores: Boolean(season),
    rows,
    season,
    scoredDates,
    places: selectedLocation === "US" ? "all states" : "this location",
    error,
  };
};
