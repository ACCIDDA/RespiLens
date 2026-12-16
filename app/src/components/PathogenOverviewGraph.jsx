import { DEFAULT_INTERVAL_DEFINITIONS } from "../config/forecastIntervals";
import { useMemo, useCallback } from "react";
import { resolvePlotLocationDisplayName } from "../utils/plotLocationDisplay";
import { useMantineColorScheme } from "@mantine/core";
import { useForecastData } from "../hooks/useForecastData";
import { DATASETS } from "../config";
import { useView } from "../hooks/useView";
import OverviewGraphCard from "./OverviewGraphCard";
import useOverviewPlot from "../hooks/useOverviewPlot";
import { ENSEMBLE_COLOR } from "../theme/mantine";
import {
  COMPACT_GROUND_TRUTH_LINE_WIDTH,
  getChartInk,
} from "../constants/chart";

const DEFAULT_TARGETS = {
  covid_forecasts: "wk inc covid hosp",
  flu_forecasts: "wk inc flu hosp",
  rsv_forecasts: "wk inc rsv hosp",
};

const VIEW_TO_DATASET = {
  covid_forecasts: "covid",
  flu_forecasts: "flu",
  rsv_forecasts: "rsv",
};

const getRangeAroundDate = (dateStr, weeksBefore = 4, weeksAfter = 4) => {
  if (!dateStr) return undefined;
  const baseDate = new Date(dateStr);
  if (Number.isNaN(baseDate.getTime())) return undefined;

  const start = new Date(baseDate);
  start.setDate(start.getDate() - weeksBefore * 7);
  const end = new Date(baseDate);
  end.setDate(end.getDate() + weeksAfter * 7);

  return [start.toISOString().split("T")[0], end.toISOString().split("T")[0]];
};

const buildIntervalTraces = (forecast, model) => {
  if (!forecast || forecast.type !== "quantile") return null;

  const predictionEntries = Object.values(forecast.predictions || {}).sort(
    (a, b) => new Date(a.date) - new Date(b.date),
  );

  const points = predictionEntries
    .map(({ date, quantiles = [], values = [] }) => ({
      date,
      value: (q) => values[quantiles.indexOf(q)],
    }))
    .filter(({ value }) => Number.isFinite(value(0.5)));
  if (!points.length) return null;

  const x = points.map(({ date }) => date);
  const median = points.map(({ value }) => value(0.5));
  const bands = [...DEFAULT_INTERVAL_DEFINITIONS]
    .reverse()
    .flatMap(({ key, label, lowerQuantile, upperQuantile }) => {
      const bounds = points.map(({ value }) => [
        value(lowerQuantile),
        value(upperQuantile),
      ]);
      if (!bounds.some((pair) => pair.every(Number.isFinite))) return [];
      const trace = {
        x,
        name: `${model} ${label}`,
        type: "scatter",
        mode: "lines",
        line: { width: 0 },
        showlegend: false,
        hoverinfo: "skip",
      };
      const alpha = { ci95: 0.16, ci80: 0.22, ci50: 0.28 }[key];
      const side = (index) =>
        bounds.map((pair) =>
          pair.every(Number.isFinite) ? pair[index] : null,
        );
      return [
        { ...trace, y: side(1) },
        {
          ...trace,
          y: side(0),
          fill: "tonexty",
          fillcolor: `rgba(13, 138, 230, ${alpha})`,
        },
      ];
    });
  return [
    ...bands,
    {
      x,
      y: median,
      name: `${model} median`,
      type: "scatter",
      mode: "lines+markers",
      line: { width: 2, color: ENSEMBLE_COLOR },
      marker: { size: 4 },
    },
  ];
};

const PathogenOverviewGraph = ({ viewType, title, location }) => {
  const { viewType: activeViewType, setViewType, getViewUrl } = useView();
  const resolvedLocation = location || "US";
  const { data, loading, error, availableDates, availableTargets, models } =
    useForecastData(resolvedLocation, viewType);
  const datasetKey = VIEW_TO_DATASET[viewType];
  const datasetConfig = datasetKey ? DATASETS[datasetKey] : null;
  const preferredTarget = DEFAULT_TARGETS[viewType];
  const selectedTarget =
    preferredTarget && availableTargets.includes(preferredTarget)
      ? preferredTarget
      : availableTargets[0];
  // conditional logic to return latest date for which there is ensemble forecast
  const selectedDate = useMemo(() => {
    if (!availableDates.length || !models.length) return null;
    const preferredModel = datasetConfig?.defaultModel;
    for (let i = availableDates.length - 1; i >= 0; i--) {
      const date = availableDates[i];
      const hasModelData =
        data?.forecasts?.[date]?.[selectedTarget]?.[preferredModel];

      if (hasModelData) {
        return date;
      }
    }
    return availableDates[availableDates.length - 1];
  }, [availableDates, data, selectedTarget, datasetConfig, models]);
  // below is logic to simply use most recent date (doesn't account for lag in ensemble forecast submission)
  // const selectedDate = availableDates[availableDates.length - 1];
  const selectedModel =
    datasetConfig?.defaultModel && models.includes(datasetConfig.defaultModel)
      ? datasetConfig.defaultModel
      : models[0];

  const chartRange = useMemo(
    () => getRangeAroundDate(selectedDate),
    [selectedDate],
  );
  const isActive =
    datasetConfig?.views?.some((view) => view.value === activeViewType) ??
    false;

  const { colorScheme } = useMantineColorScheme();
  const groundTruthColor = getChartInk(colorScheme).text;

  const buildTraces = useCallback(
    (forecastData) => {
      if (!forecastData || !selectedTarget) return [];
      const groundTruth = forecastData.ground_truth;
      const groundTruthValues = groundTruth?.[selectedTarget];
      const groundTruthTrace = groundTruthValues
        ? {
            x: groundTruth.dates || [],
            y: groundTruthValues,
            name: "Observed",
            type: "scatter",
            mode: "lines+markers",
            line: {
              color: groundTruthColor,
              width: COMPACT_GROUND_TRUTH_LINE_WIDTH,
            },
            marker: { size: 3, color: groundTruthColor },
          }
        : null;

      const forecast =
        selectedDate && selectedTarget && selectedModel
          ? forecastData.forecasts?.[selectedDate]?.[selectedTarget]?.[
              selectedModel
            ]
          : null;

      const intervalTraces = buildIntervalTraces(forecast, selectedModel);

      return [groundTruthTrace, ...(intervalTraces || [])].filter(Boolean);
    },
    [selectedDate, selectedTarget, selectedModel, groundTruthColor],
  );

  const { traces, layout } = useOverviewPlot({
    data,
    buildTraces,
    xRange: chartRange,
    yPaddingTopRatio: 0.1,
    yPaddingBottomRatio: 0.1,
    yMinFloor: 0,
  });

  const locationLabel = resolvePlotLocationDisplayName(resolvedLocation);

  return (
    <OverviewGraphCard
      title={title}
      subtitle={selectedDate ? `forecast ${selectedDate}` : null}
      loading={loading}
      loadingLabel="Loading data..."
      error={error}
      traces={traces}
      layout={layout}
      emptyLabel="No data available."
      actionActive={isActive}
      actionUrl={getViewUrl(datasetConfig?.defaultView || viewType)}
      onAction={() => setViewType(datasetConfig?.defaultView || viewType)}
      locationLabel={locationLabel}
    />
  );
};

export default PathogenOverviewGraph;
