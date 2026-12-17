import { useMemo, useRef, useCallback } from "react";
import { usePersistentXRange } from "../hooks/usePersistentXRange";
import { Stack, useMantineColorScheme } from "@mantine/core";
import Plot from "react-plotly.js";
import ModelSelector from "./ModelSelector";
import { useView } from "../hooks/useView";
import {
  CHART_CONSTANTS,
  FORECAST_LINE_OFFSET_DAYS,
  GROUND_TRUTH_LINE_WIDTH,
  GROUND_TRUTH_MARKER_SIZE,
  PLOT_CONFIG,
  RANGESLIDER_STYLE,
  getBaseChartLayout,
  getChartInk,
  getForecastDateMarks,
  getRangeSelector,
  shiftDateStringByDays,
} from "../constants/chart";
import {
  getScaleYAxis,
  getYRangeFromTraces,
  normalizeChartScale,
} from "../utils/scaleUtils";
import { useChartReset } from "../hooks/useChartReset";
import useForecastDateDrag from "../hooks/useForecastDateDrag";
import {
  extendSliderRangeForHistoricalSeasons,
  HISTORICAL_GROUND_TRUTH_LEGEND_GROUP,
} from "../utils/forecastSeasons";
import { buildPeakForecastTraces } from "../utils/peakForecastTraces";
import { copyRange, getRelayoutXRange } from "../utils/plotRange";
import ChartCaption from "./ChartCaption";
import { getPendingModels } from "../utils/pendingForecasts";

import { useSurveillanceScale } from "../hooks/useSurveillanceOverlays";
import {
  FLU_PEAK_OBSERVED_TARGET,
  extendSurveillanceXRange,
  extendSurveillanceYRange,
  forecastYRange,
} from "../utils/surveillanceOverlays";

const NO_OVERLAYS = [];
const FLU_PEAK_SEASON_START_MONTH_INDEX = 7;
const FLU_PEAK_SEASON_START_MONTH = 8;
const FLU_PEAK_SEASON_START_DAY = 1;

const toUtcDate = (dateString) => {
  const [year, month, day] = String(dateString).split("-").map(Number);
  return new Date(Date.UTC(year, month - 1, day));
};

const padNumber = (value) => String(value).padStart(2, "0");

const getFluPeakSeasonStartYear = (dateString) => {
  const date = toUtcDate(dateString);
  const year = date.getUTCFullYear();
  return date.getUTCMonth() >= FLU_PEAK_SEASON_START_MONTH_INDEX
    ? year
    : year - 1;
};

const getFluPeakSeasonStartDate = (dateString) => {
  const seasonStartYear = getFluPeakSeasonStartYear(dateString);
  return `${seasonStartYear}-${padNumber(FLU_PEAK_SEASON_START_MONTH)}-${padNumber(FLU_PEAK_SEASON_START_DAY)}`;
};

// The peak view's season runs through June 30 of its second year
const getFluPeakSeasonEndDate = (dateString) =>
  `${getFluPeakSeasonStartYear(dateString) + 1}-06-30`;

const alignDateToFluPeakSeason = (dateString, anchorSeasonStartYear) => {
  const date = toUtcDate(dateString);
  const month = date.getUTCMonth();
  const day = date.getUTCDate();
  const alignedYear =
    month >= FLU_PEAK_SEASON_START_MONTH_INDEX
      ? anchorSeasonStartYear
      : anchorSeasonStartYear + 1;

  return new Date(Date.UTC(alignedYear, month, day)).toISOString().slice(0, 10);
};

const buildHistoricalPeakGroundTruthTraces = ({
  groundTruth,
  showOtherGroundTruthSeasons,
}) => {
  if (
    !showOtherGroundTruthSeasons ||
    !groundTruth?.[FLU_PEAK_OBSERVED_TARGET]
  ) {
    return [];
  }

  const seasons = new Map();
  (groundTruth.dates || []).forEach((dateString, index) => {
    const value = groundTruth[FLU_PEAK_OBSERVED_TARGET][index];
    if (value === null || value === undefined || Number.isNaN(Number(value))) {
      return;
    }

    const seasonStartYear = getFluPeakSeasonStartYear(dateString);
    if (!seasons.has(seasonStartYear)) {
      seasons.set(seasonStartYear, []);
    }

    seasons.get(seasonStartYear).push({
      actualDate: dateString,
      value,
    });
  });

  const seasonStartYears = Array.from(seasons.keys()).sort((a, b) => a - b);
  if (seasonStartYears.length <= 1) {
    return [];
  }

  const traces = [];
  let showLegend = true;

  seasonStartYears.forEach((anchorSeasonStartYear) => {
    seasonStartYears.forEach((sourceSeasonStartYear) => {
      if (anchorSeasonStartYear === sourceSeasonStartYear) {
        return;
      }

      const sourcePoints = seasons.get(sourceSeasonStartYear) || [];
      traces.push({
        x: sourcePoints.map((point) =>
          alignDateToFluPeakSeason(point.actualDate, anchorSeasonStartYear),
        ),
        y: sourcePoints.map((point) => point.value),
        type: "scatter",
        mode: "lines",
        name: "Historical Seasons",
        legendgroup: HISTORICAL_GROUND_TRUTH_LEGEND_GROUP,
        showlegend: showLegend,
        line: { color: "#d3d3d3", width: 1.5 },
        customdata: sourcePoints.map((point) => [
          point.actualDate,
          `${sourceSeasonStartYear}-${sourceSeasonStartYear + 1}`,
          point.value,
        ]),
        hovertemplate:
          "<b>Historical season</b><br>" +
          "Source season: %{customdata[1]}<br>" +
          "Original date: %{customdata[0]}<br>" +
          "Hospitalizations: %{customdata[2]}<extra></extra>",
      });
      showLegend = false;
    });
  });

  return traces;
};

const FluPeak = ({
  data,
  peaks,
  peakDates,
  peakModels,
  surveillancePicker,
  surveillanceTraces = NO_OVERLAYS,
  selectedModels,
  setSelectedModels,
  selectedDates,
  chartScale = "linear",
  intervalVisibility = { median: true, ci50: true, ci80: true, ci95: true },
  showLegend = true,
  showOtherGroundTruthSeasons = false,
  colorSeed = null,
}) => {
  const { metadata } = useView();
  const { colorScheme } = useMantineColorScheme();
  const groundTruth = data?.ground_truth;
  // Kept across locations (the view remounts while one loads)
  const [xAxisRange, setXAxisRange] = usePersistentXRange("flu_peak");
  const plotRef = useRef(null);
  useChartReset(() => setXAxisRange(null));
  // Click the chart or drag the date line to move the (single) forecast
  // date, like the standard view. Pin the visible window first so the chart
  // does not re-centre under the pointer.
  const { containerRef, displayDates, draggingDate } = useForecastDateDrag({
    selectedDates,
    lineOffsetDays: FORECAST_LINE_OFFSET_DAYS,
    maxDates: 1,
    onBeforeCommit: (gd) => {
      const range = gd?._fullLayout?.xaxis?.range;
      if (!xAxisRange && range) setXAxisRange([...range]);
    },
  });
  const showMedian = intervalVisibility?.median ?? true;
  const show50 = intervalVisibility?.ci50 ?? true;
  const show80 = intervalVisibility?.ci80 ?? true;
  const show95 = intervalVisibility?.ci95 ?? true;
  const normalizedChartScale = normalizeChartScale(chartScale);

  const activePeakModels = useMemo(() => {
    const activeModelSet = new Set();
    const datesToCheck =
      selectedDates && selectedDates.length > 0
        ? selectedDates
        : peakDates || [];

    if (!peaks || !datesToCheck.length) return activeModelSet;

    datesToCheck.forEach((date) => {
      const dateData = peaks[date];
      if (!dateData) return;
      Object.values(dateData).forEach((metricData) => {
        if (!metricData) return;
        Object.keys(metricData).forEach((model) => activeModelSet.add(model));
      });
    });
    return activeModelSet;
  }, [peaks, selectedDates, peakDates]);

  const pendingPeakModels = useMemo(
    () => getPendingModels(peaks, selectedDates),
    [peaks, selectedDates],
  );

  const {
    meanTitle,
    commonWindow,
    transformY,
    plottedOverlays,
    overlays,
    divisor,
  } = useSurveillanceScale(
    groundTruth,
    FLU_PEAK_OBSERVED_TARGET,
    surveillanceTraces,
    normalizedChartScale,
  );

  const { plotData, rawYRange, observed, forecastTraces } = useMemo(() => {
    const traces = [];

    traces.push(
      ...buildHistoricalPeakGroundTruthTraces({
        groundTruth,
        showOtherGroundTruthSeasons,
      }),
    );

    // Continuous ground truth data
    const targetKey = FLU_PEAK_OBSERVED_TARGET;
    const observedIndex = traces.length;
    if (groundTruth && groundTruth[targetKey] && groundTruth.dates) {
      const dates = [...groundTruth.dates];
      const values = [...groundTruth[targetKey]];
      if (dates.length > 0) {
        traces.push({
          x: dates,
          y: values,
          customdata: values,
          name: "Observed",
          type: "scatter",
          mode: "lines+markers",
          line: {
            color: getChartInk(colorScheme).text,
            width: GROUND_TRUTH_LINE_WIDTH,
          },
          showlegend: true,
          marker: {
            size: GROUND_TRUTH_MARKER_SIZE,
            color: getChartInk(colorScheme).text,
          },
          hovertemplate:
            "<b>Observed</b><br>" +
            "Hospitalizations: %{customdata}<br>" +
            "Date: %{x}<extra></extra>",
        });
      }
    }

    const peakStart = traces.length;
    // Model peak predictions data
    traces.push(
      ...buildPeakForecastTraces({
        peaks,
        selectedModels,
        selectedDates,
        peakDates,
        colorSeed,
        showMedian,
        show50,
        show80,
        show95,
      }),
    );

    const rawYRange = extendSurveillanceYRange(
      getYRangeFromTraces(traces)?.map((value) => value / divisor),
      overlays,
    );
    const forecastTraces = transformY
      ? traces.map((trace) => ({ ...trace, y: trace.y.map(transformY) }))
      : traces;
    // Keep peak markers and interval whiskers above the surveillance lines.
    const plotData = [
      ...forecastTraces.slice(0, peakStart),
      ...plottedOverlays,
      ...forecastTraces.slice(peakStart),
    ];
    return {
      plotData,
      rawYRange,
      observed:
        observedIndex < peakStart ? forecastTraces[observedIndex] : null,
      forecastTraces,
    };
  }, [
    groundTruth,
    peaks,
    selectedModels,
    colorSeed,
    selectedDates,
    peakDates,
    showMedian,
    show50,
    show80,
    show95,
    showOtherGroundTruthSeasons,
    transformY,
    divisor,
    overlays,
    plottedOverlays,
    colorScheme,
  ]);

  // Observed data and forecast dates, extended to the end of the current
  // season (June 30) and to any plotted peak lying beyond it
  const fullDataRange = useMemo(() => {
    const dateCandidates = [
      ...(groundTruth?.dates || []),
      ...(peakDates || []),
    ].sort();

    if (!dateCandidates.length) {
      return null;
    }

    const lastDate = dateCandidates[dateCandidates.length - 1];
    let end = getFluPeakSeasonEndDate(lastDate);
    if (lastDate > end) end = lastDate;
    forecastTraces.forEach((trace) => {
      if (trace.legendgroup === HISTORICAL_GROUND_TRUTH_LEGEND_GROUP) return;
      (trace.x || []).forEach((x) => {
        const date = typeof x === "string" ? x.slice(0, 10) : null;
        if (!date || !/^\d{4}-\d{2}-\d{2}$/.test(date)) return;
        const plottedEnd = shiftDateStringByDays(date, 14);
        if (plottedEnd > end) end = plottedEnd;
      });
    });

    return [dateCandidates[0], end];
  }, [groundTruth, peakDates, forecastTraces]);

  // The current season, from its start through its end
  const defaultRange = useMemo(() => {
    if (!fullDataRange) {
      return null;
    }

    const lastDate = [...(groundTruth?.dates || []), ...(peakDates || [])]
      .sort()
      .at(-1);
    const start = getFluPeakSeasonStartDate(lastDate);

    return [
      start < fullDataRange[0] ? fullDataRange[0] : start,
      fullDataRange[1],
    ];
  }, [fullDataRange, groundTruth, peakDates]);

  const rangesliderRange = useMemo(
    () =>
      extendSurveillanceXRange(
        extendSliderRangeForHistoricalSeasons(fullDataRange, forecastTraces),
        plottedOverlays,
      ),
    [fullDataRange, forecastTraces, plottedOverlays],
  );

  const displayedYRange = useMemo(
    () =>
      forecastYRange(
        plotData,
        xAxisRange || defaultRange,
        CHART_CONSTANTS.Y_AXIS_PADDING_PERCENT,
        commonWindow,
        observed,
        plottedOverlays,
      ),
    [
      plotData,
      xAxisRange,
      defaultRange,
      commonWindow,
      observed,
      plottedOverlays,
    ],
  );

  const handlePlotUpdate = useCallback(
    (figure) => {
      const nextXRange = getRelayoutXRange(figure, plotData);
      if (
        nextXRange &&
        JSON.stringify(nextXRange) !== JSON.stringify(xAxisRange)
      ) {
        setXAxisRange(nextXRange);
      }
    },
    [xAxisRange, setXAxisRange, plotData],
  );

  const layout = useMemo(() => {
    const base = getBaseChartLayout(colorScheme);
    const dateMarks = getForecastDateMarks(
      colorScheme,
      displayDates,
      draggingDate,
    );
    return {
      ...base,
      // Sized by its container (like the standard view), not the window,
      // so it never spills past the content column
      margin: { l: 60, r: 30, t: 30, b: 50 },
      showlegend: showLegend,
      hovermode: "closest",
      hoverlabel: { namelength: -1 },
      dragmode: false,
      xaxis: {
        ...base.xaxis,
        range: copyRange(xAxisRange || defaultRange),
        rangeslider: rangesliderRange
          ? { ...RANGESLIDER_STYLE, range: rangesliderRange }
          : undefined,
        rangeselector: getRangeSelector(colorScheme),
      },
      yaxis: {
        ...base.yaxis,
        ...getScaleYAxis({
          scale: normalizedChartScale,
          rawRange: rawYRange,
          range: displayedYRange,
          title: meanTitle || "Flu Hospitalizations",
          formatValue: (value) => Number(value).toLocaleString(),
        }),
      },

      // The season so far is shaded up to the forecast date's line
      shapes: [
        ...displayDates.map((dateStr) => ({
          type: "rect",
          xref: "x",
          yref: "paper",
          x0: getFluPeakSeasonStartDate(dateStr),
          x1: shiftDateStringByDays(dateStr, FORECAST_LINE_OFFSET_DAYS),
          y0: 0,
          y1: 1,
          fillcolor:
            colorScheme === "dark"
              ? "rgba(255, 255, 255, 0.05)"
              : "rgba(128, 128, 128, 0.1)",
          line: { width: 0 },
          layer: "below",
        })),
        ...dateMarks.shapes,
      ],
      annotations: dateMarks.annotations,
    };
  }, [
    colorScheme,
    displayDates,
    draggingDate,
    defaultRange,
    rangesliderRange,
    xAxisRange,
    displayedYRange,
    normalizedChartScale,
    rawYRange,
    meanTitle,
    showLegend,
  ]);

  return (
    <Stack gap="md">
      <div
        ref={containerRef}
        style={{ width: "100%", height: "min(880px, 60vh)", minHeight: 340 }}
      >
        <Plot
          ref={plotRef}
          data={plotData}
          layout={layout}
          config={PLOT_CONFIG}
          style={{ width: "100%", height: "100%" }}
          useResizeHandler={true}
          onRelayout={(figure) => handlePlotUpdate(figure)}
        />
      </div>
      <Stack gap={2}>
        <ChartCaption forecastNote />
        {surveillancePicker}
        <ModelSelector
          showDashedNote={false}
          models={peakModels}
          selectedModels={selectedModels}
          setSelectedModels={setSelectedModels}
          activeModels={activePeakModels}
          pendingModels={pendingPeakModels}
          modelInfo={metadata?.model_info}
          target="peak inc flu hosp"
          selectedDates={selectedDates}
          colorSeed={colorSeed}
          keyboardShortcut
        />
      </Stack>
    </Stack>
  );
};

export default FluPeak;
