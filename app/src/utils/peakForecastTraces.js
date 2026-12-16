import { DEFAULT_INTERVAL_DEFINITIONS } from "../config/forecastIntervals";
import { getModelStyle } from "../config/datasets";
import { hexToRgba } from "./modelColorUtils";
import { describePending } from "./pendingForecasts";

/**
 * Peak forecasts (FluSight's "peak inc flu hosp" and "peak week inc flu
 * hosp") as Plotly traces: per model and forecast date, a marker at the
 * median peak size in the median peak week, with whiskers for the 50%, 80%, and 95%
 * intervals of both. Used by the peak view and the state summary, which adds
 * them to its admissions chart (`nameSuffix` keeps them apart in its legend).
 * MetroCast passes its own targets (peaks computed from the long-term models'
 * sample seasons), puts the peaks in each model's own legend entry
 * (`showLegendEntry: false`), and draws them smaller on its city tiles.
 */
export const buildPeakForecastTraces = ({
  peaks,
  selectedModels,
  selectedDates,
  peakDates = [],
  colorSeed = null,
  showMedian = true,
  show50 = true,
  show80 = true,
  show95 = true,
  nameSuffix = "",
  sizeTarget = "peak inc flu hosp",
  weekTarget = "peak week inc flu hosp",
  sizeLabel = "Peak hospitalization",
  formatValue = (value) => Math.round(value).toLocaleString(),
  modelColorFn = null,
  showLegendEntry = true,
  compact = false,
}) => {
  const traces = [];
  if (!peaks || !selectedModels?.length) return traces;

  const rawDates =
    selectedDates && selectedDates.length > 0 ? selectedDates : peakDates || [];
  const datesToCheck = [...rawDates].sort(); // Sort chronological

  selectedModels.forEach((model) => {
    const xValues = [];
    const yValues = [];
    const hoverTexts = [];
    const pointColors = [];

    // Base color for this model (Solid, used for Legend)
    const style = getModelStyle(model, {
      shownModels: selectedModels,
      colorSeed,
    });
    const baseColorHex = modelColorFn ? modelColorFn(model) : style.color;
    const modelMarker = style.marker;
    const capSize = compact ? 6 : 10;
    // Set when a shown peak comes from an open hub PR
    let pending = null;
    const width50 = compact ? 2.5 : 4;

    datesToCheck.forEach((refDate, index) => {
      const dateData = peaks[refDate];
      if (!dateData) return;

      const intensityData = dateData[sizeTarget]?.[model];
      if (!intensityData || !intensityData.predictions) return;

      // extract prediction intervals
      const iPreds = intensityData.predictions;
      const getVal = (q) => {
        const idx = iPreds.quantiles.indexOf(q);
        return idx !== -1 ? iPreds.values[idx] : null;
      };

      const medianVal = getVal(0.5);
      if (medianVal === null) return;

      const timingData = dateData[weekTarget]?.[model];
      if (!timingData || !timingData.predictions) return;

      const pointPending = intensityData.pending || timingData.pending || null;
      pending = pending || pointPending;
      const tPreds = timingData.predictions;
      const dateArray = tPreds["peak week"] || tPreds["values"];
      const probArray = tPreds["probabilities"];

      const weekAt = (q) => {
        if (!probArray?.length) return null;
        let cumulative = 0;
        const index = probArray.findIndex((p) => (cumulative += p) >= q);
        return dateArray?.[index < 0 ? probArray.length - 1 : index];
      };
      const bestDateStr =
        weekAt(0.5) ?? dateArray?.[Math.floor(dateArray.length / 2)];
      if (!bestDateStr) return;

      const normalizedDate = bestDateStr;
      // Gradient Opacity Calculation
      const minOpacity = 0.4;
      const alpha =
        datesToCheck.length === 1
          ? 1.0
          : minOpacity + (index / (datesToCheck.length - 1)) * (1 - minOpacity);

      const dynamicColor = hexToRgba(baseColorHex, alpha);

      const timingRows = [];
      const burdenRows = [];
      const visible = { ci50: show50, ci80: show80, ci95: show95 };
      for (const { key, label, lowerQuantile, upperQuantile } of [
        ...DEFAULT_INTERVAL_DEFINITIONS,
      ].reverse()) {
        if (!visible[key]) continue;
        const size = [getVal(lowerQuantile), getVal(upperQuantile)];
        const weeks = [weekAt(lowerQuantile), weekAt(upperQuantile)];
        const capped = key === "ci95";
        const width = { ci95: 1, ci80: compact ? 1.6 : 2.5, ci50: width50 }[
          key
        ];
        const whisker = (x, y, symbol) => ({
          x,
          y,
          mode: capped ? "lines+markers" : "lines",
          line: { color: dynamicColor, width, dash: capped ? "dash" : "solid" },
          marker: {
            symbol,
            color: dynamicColor,
            size: capSize,
            line: { width: 1, color: dynamicColor },
          },
          legendgroup: model + nameSuffix,
          showlegend: false,
          hoverinfo: "skip",
        });
        if (size.every(Number.isFinite)) {
          traces.push(
            whisker([normalizedDate, normalizedDate], size, "line-ew"),
          );
          burdenRows.unshift(
            `${label}: [${size.map((v) => formatValue(v)).join(" - ")}]<br>`,
          );
        }
        if (weeks.every(Boolean)) {
          traces.push(whisker(weeks, [medianVal, medianVal], "line-ns"));
          timingRows.unshift(`${label}: [${weeks.join(" - ")}]<br>`);
        }
      }
      if (showMedian) {
        xValues.push(bestDateStr);
        yValues.push(medianVal);
        pointColors.push(dynamicColor);
      }

      const formattedMedian = formatValue(medianVal);
      hoverTexts.push(
        `${model}<br>` +
          (pointPending ? `<i>${describePending(pointPending)}</i><br>` : "") +
          `<b>Peak timing:</b><br>` +
          `Median Week: <b>${bestDateStr}</b><br>` +
          timingRows.join("") +
          `<span style="border-bottom: 1px solid #ccc; display: block; margin: 5px 0;"></span>` +
          `<b>${sizeLabel}:</b><br>` +
          `Median: <b>${formattedMedian}</b><br>` +
          burdenRows.join("") +
          `<span style="color: #ffffff; font-size: 0.8em">predicted as of ${refDate}</span>`,
      );
    });

    // actual trace
    if (showMedian && xValues.length > 0) {
      traces.push({
        x: xValues,
        y: yValues,
        name: model + nameSuffix,
        type: "scatter",
        mode: "markers",
        marker: {
          color: pointColors,
          size: compact ? 7 : 12,
          symbol: modelMarker,
          line: { width: 1, color: "white" },
        },
        hoverlabel: {
          font: { color: "#ffffff" },
          bordercolor: "#ffffff", // maakes border white
        },
        hovertemplate: "%{text}<extra></extra>",
        text: hoverTexts,
        showlegend: false,
        legendgroup: model + nameSuffix,
      });

      // dummy legend
      if (!showLegendEntry) return;
      traces.push({
        x: [null],
        y: [null],
        name: model + (pending ? ` (PR #${pending.pr})` : "") + nameSuffix,
        type: "scatter",
        mode: "markers",
        marker: {
          color: baseColorHex,
          size: 12,
          symbol: modelMarker,
          line: { width: 1, color: "white" },
        },
        showlegend: true,
        legendgroup: model + nameSuffix,
      });
    }
  });
  return traces;
};
