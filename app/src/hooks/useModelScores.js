import { useMemo } from "react";
import { evaluateModels, selectForecasts } from "../utils/evaluation";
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
 * @param {"season"|"8"|"selected"} period - That whole season, its last 8 forecast dates scored, or the selected dates
 * @param {boolean} isNeeded - Whether to load them: the files are large
 * @returns {{hasScores: boolean, rows: Object[]|null, season: string|undefined, scoredDates: string[], baseline: string|undefined, horizons: string, places: string, error: Error|undefined}}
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
    return period === "8" ? file.dates.slice(-8) : file.dates;
  }, [file, period, selectedDates]);
  const rows = useMemo(
    () =>
      file
        ? evaluateModels(
            selectForecasts(file, {
              from: file.dates[0],
              to: file.dates.at(-1),
              only: scoredDates,
              horizon: null,
              location: selectedLocation === "US" ? null : selectedLocation,
              minSubmitted,
            }),
          )
        : null,
    [file, selectedLocation, minSubmitted, scoredDates],
  );
  return {
    hasScores: Boolean(season),
    rows,
    season,
    scoredDates,
    baseline: file?.baseline,
    horizons:
      currentDataset?.shortName === "metrocast"
        ? "only the 4-week-ahead forecasts (horizons 0–3) are scored"
        : "all horizons",
    places: selectedLocation === "US" ? "all states" : "this location",
    error,
  };
};
