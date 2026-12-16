import { DEFAULT_INTERVAL_DEFINITIONS } from "../config/forecastIntervals";
import { useMemo } from "react";
import { getVisiblePredictions } from "../utils/forecastPredictions";
import { getModelStyle } from "../config/datasets";
import { describePending } from "../utils/pendingForecasts";
import { calculateRelativeWIS } from "../utils/forecastleScoring";
import { buildHistoricalGroundTruthTraces } from "../utils/forecastSeasons";

const defaultFormatValue = (value) =>
  value.toLocaleString(undefined, { maximumFractionDigits: 2 });

const buildDefaultModelHoverText = ({
  model,
  pointDate,
  formattedMedian,
  formattedIntervals,
  issuedDate,
  formattedRelativeWis,
  valueSuffix,
  showMedian,
  pending = null,
}) => {
  const rows = [`<b>${model}</b><br>Date: ${pointDate}<br>`];
  if (pending) {
    rows.push(`<i>${describePending(pending)}</i><br>`);
  }

  if (showMedian && formattedMedian !== null) {
    rows.push(`Median: <b>${formattedMedian}${valueSuffix}</b><br>`);
  }

  formattedIntervals.forEach((interval) => {
    rows.push(
      `${interval.label}: [${interval.formattedRange}${valueSuffix}]<br>`,
    );
  });

  if (formattedRelativeWis !== null) {
    rows.push(`rWIS: <b>${formattedRelativeWis}</b><br>`);
  }

  rows.push(
    `<span style="color: rgba(255,255,255,0.8); font-size: 0.8em">predicted as of ${issuedDate}</span>` +
      `<extra></extra>`,
  );

  return rows.join("");
};

const findQuantileValue = (quantiles, values, requestedQuantile) => {
  const index = quantiles.findIndex(
    (quantile) => Number(quantile) === requestedQuantile,
  );
  return index !== -1 ? values[index] : null;
};

const extractPredictionSummary = (prediction) => {
  if (!prediction) return null;

  const { quantiles = [], values = [] } = prediction;
  const normalizedQuantiles = quantiles.map((quantile) => Number(quantile));
  const median = findQuantileValue(normalizedQuantiles, values, 0.5);

  if (!Number.isFinite(median)) {
    return null;
  }

  return { quantiles: normalizedQuantiles, values, median };
};

// Forecast hovers use the full set, independent of the visible bands.
// Forecastle and tournaments keep their separate five-quantile score.
const scoringQuantiles = [
  0.5,
  ...DEFAULT_INTERVAL_DEFINITIONS.flatMap(
    ({ lowerQuantile, upperQuantile }) => [lowerQuantile, upperQuantile],
  ),
];

// For symmetric quantiles, WIS is twice the mean quantile loss.
const forecastWIS = (observed, prediction) => {
  if (!prediction) return null;
  let loss = 0;
  for (const q of scoringQuantiles) {
    const value = findQuantileValue(prediction.quantiles, prediction.values, q);
    if (!Number.isFinite(value)) return null;
    const error = observed - value;
    loss += error >= 0 ? q * error : (1 - q) * -error;
  }
  return (2 * loss) / scoringQuantiles.length;
};

const buildIntervalFillColor = (modelColor, intervalIndex, intervalCount) => {
  const alphaStart = 0.1;
  const alphaEnd = 0.34;
  const denominator = Math.max(1, intervalCount - 1);
  const alpha =
    intervalCount === 1
      ? alphaEnd
      : alphaStart + ((alphaEnd - alphaStart) * intervalIndex) / denominator;
  const alphaHex = Math.round(alpha * 255)
    .toString(16)
    .padStart(2, "0");
  return `${modelColor}${alphaHex}`;
};

const useQuantileForecastTraces = ({
  groundTruth,
  forecasts,
  selectedDates,
  selectedModels,
  target,
  groundTruthLabel = "Observed",
  groundTruthValueFormat = "%{y}",
  valueSuffix = "",
  formatValue = defaultFormatValue,
  modelHoverBuilder = null,
  modelColorFn = null,
  colorSeed = null,
  modelLineWidth = 2,
  modelMarkerSize = 6,
  groundTruthLineWidth = 1.5,
  groundTruthMarkerSize = 4,
  groundTruthColor = "black",
  showLegendForFirstDate = true,
  fillMissingQuantiles = false,
  showNowcasts = false,
  showMedian = true,
  show50 = true,
  show80 = true,
  show95 = true,
  intervalDefinitions = null,
  intervalVisibility = null,
  transformY = null,
  groundTruthHoverFormatter = null,
  baselineModelName = null,
  showOtherGroundTruthSeasons = false,
}) => {
  return useMemo(() => {
    if (!groundTruth || !forecasts || selectedDates.length === 0 || !target) {
      return { traces: [], rawYRange: null, hasForecastTraces: false };
    }

    const groundTruthValues = groundTruth[target];
    if (!groundTruthValues) {
      console.warn(`Ground truth data not found for target: ${target}`);
      return { traces: [], rawYRange: null, hasForecastTraces: false };
    }

    let rawMin = Infinity;
    let rawMax = -Infinity;
    const updateRange = (value) => {
      if (value === null || value === undefined) return;
      const numeric = Number(value);
      if (Number.isNaN(numeric)) return;
      rawMin = Math.min(rawMin, numeric);
      rawMax = Math.max(rawMax, numeric);
    };

    groundTruthValues.forEach((value) => updateRange(value));
    const observedValueByDate = new Map(
      (groundTruth.dates || []).map((date, index) => [
        date,
        groundTruthValues[index],
      ]),
    );

    const groundTruthY = transformY
      ? groundTruthValues.map((value) => transformY(value))
      : groundTruthValues;

    const groundTruthTrace = {
      x: groundTruth.dates || [],
      y: groundTruthY,
      name: groundTruthLabel,
      type: "scatter",
      mode: "lines+markers",
      line: {
        color: groundTruthColor,
        width: groundTruthLineWidth,
        dash: "solid",
      },
      marker: { size: groundTruthMarkerSize, color: groundTruthColor },
    };

    if (groundTruthHoverFormatter) {
      groundTruthTrace.text = groundTruthValues.map((value) =>
        groundTruthHoverFormatter(value),
      );
      groundTruthTrace.hovertemplate = `<b>${groundTruthLabel}</b><br>Date: %{x}<br>Value: <b>%{text}${valueSuffix}</b><extra></extra>`;
    } else {
      groundTruthTrace.hovertemplate = `<b>${groundTruthLabel}</b><br>Date: %{x}<br>Value: <b>${groundTruthValueFormat}${valueSuffix}</b><extra></extra>`;
    }

    // Each model's entry goes on its first drawn date, which may not be the
    // first selected one
    const modelsInLegend = new Set();
    const modelTraces = selectedModels.flatMap((model) =>
      selectedDates.flatMap((date) => {
        const forecastsForDate = forecasts[date] || {};
        const forecast = forecastsForDate[target]?.[model];
        if (!forecast || forecast.type !== "quantile") return [];
        const baselineForecast =
          baselineModelName && forecastsForDate[target]
            ? forecastsForDate[target][baselineModelName]
            : null;
        const baselinePredictionsByDate = new Map(
          Object.values(baselineForecast?.predictions || {}).map(
            (prediction) => [prediction.date, prediction],
          ),
        );

        const forecastDates = [];
        const medianValues = [];
        const hoverTexts = [];
        const visibility = {
          ci50: show50,
          ci80: show80,
          ci95: show95,
          ...intervalVisibility,
        };
        const activeIntervalDefinitions = (
          intervalDefinitions ?? DEFAULT_INTERVAL_DEFINITIONS
        ).filter(({ key }) => visibility[key] ?? true);
        const intervalSeries = Object.fromEntries(
          activeIntervalDefinitions.map((definition) => [
            definition.key,
            {
              definition,
              dates: [],
              lower: [],
              upper: [],
            },
          ]),
        );

        const sortedPredictions = getVisiblePredictions(
          forecast.predictions,
          date,
          showNowcasts,
        ).sort((a, b) => new Date(a.date) - new Date(b.date));

        sortedPredictions.forEach((pred) => {
          const pointDate = pred.date;
          const predictionSummary = extractPredictionSummary(pred);
          const normalizedQuantiles = predictionSummary?.quantiles ?? [];
          const values = predictionSummary?.values ?? [];
          const resolvedMedian = predictionSummary?.median ?? null;
          const formattedIntervals = [];

          activeIntervalDefinitions.forEach((definition) => {
            const lowerValue = findQuantileValue(
              normalizedQuantiles,
              values,
              definition.lowerQuantile,
            );
            const upperValue = findQuantileValue(
              normalizedQuantiles,
              values,
              definition.upperQuantile,
            );
            if (
              definition.key === "ci80" &&
              (!Number.isFinite(lowerValue) || !Number.isFinite(upperValue))
            )
              return;
            const resolvedLower =
              lowerValue ?? (fillMissingQuantiles ? resolvedMedian : null);
            const resolvedUpper =
              upperValue ?? (fillMissingQuantiles ? resolvedMedian : null);

            if (
              resolvedLower === null ||
              resolvedUpper === null ||
              resolvedLower === undefined ||
              resolvedUpper === undefined
            ) {
              return;
            }

            intervalSeries[definition.key].dates.push(pointDate);
            intervalSeries[definition.key].lower.push(
              transformY ? transformY(resolvedLower) : resolvedLower,
            );
            intervalSeries[definition.key].upper.push(
              transformY ? transformY(resolvedUpper) : resolvedUpper,
            );
            updateRange(resolvedLower);
            updateRange(resolvedUpper);
            formattedIntervals.push({
              label: definition.label,
              formattedRange: `${formatValue(resolvedLower)} - ${formatValue(resolvedUpper)}`,
            });
          });

          if (resolvedMedian === null && formattedIntervals.length === 0) {
            return;
          }

          if (resolvedMedian !== null) {
            forecastDates.push(pointDate);
            if (showMedian) {
              medianValues.push(
                transformY ? transformY(resolvedMedian) : resolvedMedian,
              );
              updateRange(resolvedMedian);
            }
          }

          const formattedMedian =
            resolvedMedian === null ? null : formatValue(resolvedMedian);
          const observedValue = observedValueByDate.get(pointDate);
          let formattedRelativeWis = null;

          const baseline = baselinePredictionsByDate.get(pointDate);
          if (baseline && Number.isFinite(observedValue)) {
            const relativeWis = calculateRelativeWIS(
              forecastWIS(observedValue, predictionSummary),
              forecastWIS(observedValue, extractPredictionSummary(baseline)),
            );

            if (Number.isFinite(relativeWis)) {
              formattedRelativeWis = relativeWis.toFixed(3);
            }
          }

          const hoverText = modelHoverBuilder
            ? modelHoverBuilder({
                model,
                pointDate,
                formattedMedian,
                formattedIntervals,
                issuedDate: date,
                formattedRelativeWis,
                valueSuffix,
                pending: forecast.pending,
              })
            : buildDefaultModelHoverText({
                model,
                pointDate,
                formattedMedian,
                formattedIntervals,
                issuedDate: date,
                formattedRelativeWis,
                valueSuffix,
                showMedian,
                pending: forecast.pending,
              });

          if (resolvedMedian !== null) {
            hoverTexts.push(hoverText);
          }
        });

        const hasIntervalSeries = Object.values(intervalSeries).some(
          (series) => series.dates.length > 0,
        );
        if (forecastDates.length === 0 && !hasIntervalSeries) return [];

        const modelStyle = getModelStyle(model, {
          shownModels: selectedModels,
          colorSeed,
        });
        const modelColor = modelColorFn
          ? modelColorFn(model)
          : modelStyle.color;
        // From an open hub PR: dotted, and named so in the legend
        const pending = forecast.pending || null;
        const modelDash = pending
          ? "dot"
          : modelStyle.dashed
            ? "dash"
            : "solid";
        const traceName = pending ? `${model} (PR #${pending.pr})` : model;
        const needsLegendEntry = !modelsInLegend.has(model);

        const traces = [];

        const plottedIntervals = activeIntervalDefinitions.filter(
          ({ key }) => intervalSeries[key].dates.length > 0,
        );
        plottedIntervals.forEach((definition, intervalIndex) => {
          const series = intervalSeries[definition.key];
          traces.push({
            x: [...series.dates, ...series.dates.slice().reverse()],
            y: [...series.upper, ...series.lower.slice().reverse()],
            fill: "toself",
            fillcolor: buildIntervalFillColor(
              modelColor,
              plottedIntervals.length - 1 - intervalIndex,
              plottedIntervals.length,
            ),
            line: { color: "transparent" },
            showlegend: false,
            type: "scatter",
            name: `${model} ${definition.label}`,
            hoverinfo: "none",
            legendgroup: model,
          });
        });

        if (showMedian && forecastDates.length > 0) {
          traces.push({
            x: forecastDates,
            y: medianValues,
            name: traceName,
            type: "scatter",
            mode: "lines+markers",
            line: { color: modelColor, width: modelLineWidth, dash: modelDash },
            marker: {
              size: modelMarkerSize,
              color: modelColor,
              symbol: modelStyle.marker,
            },
            showlegend: showLegendForFirstDate && needsLegendEntry,
            legendgroup: model,
            text: hoverTexts,
            hovertemplate: "%{text}",
            hoverlabel: {
              bgcolor: modelColor,
              font: { color: "#ffffff" },
              bordercolor: "#ffffff",
            },
          });
        }

        if (
          (showMedian && forecastDates.length === 0 && hasIntervalSeries) ||
          (!showMedian && hasIntervalSeries)
        ) {
          traces.push({
            x: [null],
            y: [null],
            name: traceName,
            type: "scatter",
            mode: "lines",
            line: { color: modelColor, width: modelLineWidth, dash: modelDash },
            showlegend: showLegendForFirstDate && needsLegendEntry,
            legendgroup: model,
            hoverinfo: "skip",
          });
        }

        if (traces.length > 0) modelsInLegend.add(model);
        return traces;
      }),
    );

    const historicalGroundTruthTraces = showOtherGroundTruthSeasons
      ? buildHistoricalGroundTruthTraces({
          groundTruth,
          target,
          transformY,
          groundTruthLineWidth,
          groundTruthHoverFormatter,
          valueSuffix,
        })
      : [];

    const rawYRange =
      rawMin === Infinity || rawMax === -Infinity ? null : [rawMin, rawMax];

    return {
      traces: [
        groundTruthTrace,
        ...historicalGroundTruthTraces,
        ...modelTraces,
      ],
      rawYRange,
      hasForecastTraces: modelTraces.length > 0,
    };
  }, [
    groundTruth,
    forecasts,
    selectedDates,
    selectedModels,
    target,
    groundTruthLabel,
    groundTruthValueFormat,
    valueSuffix,
    formatValue,
    modelHoverBuilder,
    modelColorFn,
    colorSeed,
    modelLineWidth,
    modelMarkerSize,
    groundTruthLineWidth,
    groundTruthMarkerSize,
    groundTruthColor,
    showLegendForFirstDate,
    fillMissingQuantiles,
    showNowcasts,
    showMedian,
    show50,
    show80,
    show95,
    intervalDefinitions,
    intervalVisibility,
    transformY,
    groundTruthHoverFormatter,
    baselineModelName,
    showOtherGroundTruthSeasons,
  ]);
};

export default useQuantileForecastTraces;
