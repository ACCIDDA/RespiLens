import {
  useState,
  useEffect,
  useLayoutEffect,
  useMemo,
  useCallback,
  useRef,
} from "react";
import { usePersistentXRange } from "../../hooks/usePersistentXRange";
import {
  useMantineColorScheme,
  Stack,
  Text,
  Center,
  Box,
  UnstyledButton,
} from "@mantine/core";
import Plot from "react-plotly.js";
import ModelSelector from "../ModelSelector";
import { DATASETS } from "../../config";
import { getModelStyle } from "../../config/datasets";
import { useView } from "../../hooks/useView";
import { useChartReset } from "../../hooks/useChartReset";
import {
  CHART_CONSTANTS,
  FORECAST_LINE_OFFSET_DAYS,
  GROUND_TRUTH_LINE_WIDTH,
  GROUND_TRUTH_MARKER_SIZE,
  PLOT_CONFIG,
  RANGESLIDER_STYLE,
  COMPACT_GROUND_TRUTH_LINE_WIDTH,
  getBaseChartLayout,
  getChartInk,
  getForecastDateMarks,
  getRangeSelector,
} from "../../constants/chart";
import {
  targetDisplayNameMap,
  targetYAxisLabelMap,
} from "../../utils/mapUtils";
import { fetchJson, getDataPath } from "../../utils/paths";
import { useAsyncData } from "../../hooks/useAsyncData";
import { useSurveillanceSeries } from "../../hooks/useSurveillanceOverlays";
import useQuantileForecastTraces from "../../hooks/useQuantileForecastTraces";
import useForecastDateDrag from "../../hooks/useForecastDateDrag";
import {
  getScaleYAxis,
  getYRangeFromTraces,
  normalizeChartScale,
  transformValueForScale,
} from "../../utils/scaleUtils";
import { getVisiblePredictions } from "../../utils/forecastPredictions";
import { extendSliderRangeForHistoricalSeasons } from "../../utils/forecastSeasons";
import { copyRange, getRelayoutXRange } from "../../utils/plotRange";
import ChartCaption from "../ChartCaption";
import {
  fetchPendingForecasts,
  getPendingModels,
  mergePendingForecasts,
} from "../../utils/pendingForecasts";
import { buildPeakForecastTraces } from "../../utils/peakForecastTraces";
import {
  extendSurveillanceXRange,
  extendSurveillanceYRange,
} from "../../utils/surveillanceOverlays";

const NO_OVERLAYS = [];
const legendKey = (trace) => trace.legendgroup || trace.name;

const METRO_STATE_MAP = {
  California: "CA",
  Colorado: "CO",
  Georgia: "GA",
  Indiana: "IN",
  Maine: "ME",
  Maryland: "MD",
  Massachusetts: "MA",
  Minnesota: "MN",
  "New York": "NY",
  "South Carolina": "SC",
  Texas: "TX",
  Utah: "UT",
  Virginia: "VA",
  "North Carolina": "NC",
  Oregon: "OR",
};

// The "4 weeks" span shows horizons 0-3; long-term models go further
const SHORT_TERM_MAX_HORIZON = 3;

const MODEL_TAGS = {
  short: { label: "ST", title: "Short-term forecast (4 weeks)" },
  long: {
    label: "LT",
    title: "Long-term forecast through the end of the season",
  },
  both: {
    label: "ST, LT",
    title: "Short-term and long-term forecast through the end of the season",
  },
};

// Same height as the other forecast charts
const MAIN_PLOT_HEIGHT = "min(880px, 60vh)";
const TILE_PLOT_HEIGHT = 150;

// State view: the state's chart (and its model list) takes the left two
// thirds; the city tiles fill the column beside it, two per row, then wrap
// into full rows below. The main block spans as many tile rows as its
// height needs, measured as it resizes.
const MetroStateLayout = ({ main, tiles }) => {
  const mainRef = useRef(null);
  const tilesRef = useRef(null);
  const [rows, setRows] = useState(1);

  useLayoutEffect(() => {
    const mainEl = mainRef.current;
    const layoutEl = tilesRef.current;
    if (!mainEl || !layoutEl) return undefined;
    const measure = () => {
      const tile = layoutEl.querySelector(".respilens-metro-tile-cell");
      if (!tile) return;
      const gap = parseFloat(getComputedStyle(layoutEl).rowGap) || 0;
      const tileHeight = tile.getBoundingClientRect().height;
      const mainHeight = mainEl.getBoundingClientRect().height;
      setRows(Math.max(1, Math.round((mainHeight + gap) / (tileHeight + gap))));
    };
    const observer = new ResizeObserver(measure);
    observer.observe(mainEl);
    measure();
    return () => observer.disconnect();
  }, [tiles.length]);

  return (
    <div
      ref={tilesRef}
      className="respilens-metro-layout"
      style={{ "--metro-main-rows": rows }}
    >
      <div ref={mainRef} className="respilens-metro-main">
        {main}
      </div>
      {tiles}
    </div>
  );
};

export const MetroPlotCard = ({
  locationData,
  title,
  isSmall = false,
  colorScheme,
  selectedTarget,
  selectedModels,
  selectedDates,
  getDefaultRange,
  xAxisRange,
  setXAxisRange,
  chartScale,
  intervalVisibility,
  showLegend = true,
  legendForExport = false,
  showNowcasts = false,
  showSampleTrajectories = false,
  showOtherGroundTruthSeasons = false,
  span = "4wk",
  colorSeed = null,
  // Optional: a color per model instead of its usual one
  modelColorFn = null,
  // Optional: more traces drawn over the forecasts, in data units
  extraTraces = null,
  surveillanceTraces = NO_OVERLAYS,
  hiddenLegendGroups,
  setHiddenLegendGroups,
  // Optional: the small chart's height in px
  tileHeight = TILE_PLOT_HEIGHT,
  // Optional: the legend name of the observed series
  groundTruthLabel = "Ground Truth Data",
  // Long-term models' peak forecasts (size and week, from their sample
  // seasons); on by default over the full season
  showPeaks = span === "season",
  // With peaks shown, the weekly quantiles of the models that have one (off:
  // the peak alone)
  showLongTermQuantiles = true,
}) => {
  const groundTruth = locationData?.ground_truth;
  const allForecasts = locationData?.forecasts;
  const sampleTrajectories = locationData?.sample_trajectories;
  const normalizedChartScale = normalizeChartScale(chartScale);

  // "4 weeks" cuts every model to horizons 0-3; "Full season" keeps the
  // long-term models' later horizons
  const forecasts = useMemo(() => {
    if (!allForecasts || span !== "4wk") return allForecasts;
    const trimmed = {};
    selectedDates.forEach((date) => {
      const targetData = allForecasts[date]?.[selectedTarget];
      if (!targetData) return;
      const models = {};
      Object.entries(targetData).forEach(([model, forecast]) => {
        const predictions = Object.fromEntries(
          Object.entries(forecast.predictions || {}).filter(
            ([horizon]) => Number(horizon) <= SHORT_TERM_MAX_HORIZON,
          ),
        );
        models[model] = { ...forecast, predictions };
      });
      trimmed[date] = { [selectedTarget]: models };
    });
    return trimmed;
  }, [allForecasts, span, selectedDates, selectedTarget]);

  // Models with a peak forecast on the selected dates: by default they show
  // only that, their weekly quantiles on request
  const peakOnlyModels = useMemo(() => {
    const models = new Set();
    if (!showPeaks || showLongTermQuantiles || !locationData?.peaks)
      return models;
    selectedDates.forEach((date) => {
      Object.keys(
        locationData.peaks[date]?.[`peak ${selectedTarget}`] || {},
      ).forEach((model) => models.add(model));
    });
    return models;
  }, [
    showPeaks,
    showLongTermQuantiles,
    locationData?.peaks,
    selectedDates,
    selectedTarget,
  ]);

  const drawnForecasts = useMemo(() => {
    if (!peakOnlyModels.size || !forecasts) return forecasts;
    const kept = {};
    Object.entries(forecasts).forEach(([date, byTarget]) => {
      const models = byTarget?.[selectedTarget];
      if (!models) return;
      kept[date] = {
        [selectedTarget]: Object.fromEntries(
          Object.entries(models).filter(([m]) => !peakOnlyModels.has(m)),
        ),
      };
    });
    return kept;
  }, [forecasts, peakOnlyModels, selectedTarget]);

  // Last forecast week, so the full season window reaches it. Taken from
  // every forecast, drawn or peak only, so all charts share the season's
  // window (the city tiles stay comparable)
  const lastForecastDate = useMemo(() => {
    if (span !== "season" || !forecasts) return null;
    let last = null;
    selectedDates.forEach((date) => {
      const targetData = forecasts[date]?.[selectedTarget];
      selectedModels.forEach((model) => {
        Object.values(targetData?.[model]?.predictions || {}).forEach(
          (prediction) => {
            if (!last || prediction.date > last) last = prediction.date;
          },
        );
      });
    });
    return last;
  }, [span, forecasts, selectedDates, selectedTarget, selectedModels]);

  const getRange = useCallback(
    (forRangeslider = false) => {
      const range = getDefaultRange(forRangeslider);
      if (!range || !lastForecastDate) return range;
      const end = new Date(lastForecastDate);
      end.setDate(end.getDate() + 7);
      const endDate = end.toISOString().split("T")[0];
      return [range[0], endDate > range[1] ? endDate : range[1]];
    },
    [getDefaultRange, lastForecastDate],
  );

  const calculateYRange = useCallback(
    (plotData, xRange) => {
      if (!plotData?.length || !xRange || !selectedTarget) return null;
      let minY = Infinity,
        maxY = -Infinity;
      const [startX, endX] = xRange;
      const start = new Date(startX),
        end = new Date(endX);

      plotData.forEach((trace) => {
        if (!trace.x || !trace.y) return;
        for (let i = 0; i < trace.x.length; i++) {
          const d = new Date(trace.x[i]);
          if (d >= start && d <= end) {
            const v = trace.y[i];
            if (Number.isFinite(v)) {
              minY = Math.min(minY, v);
              maxY = Math.max(maxY, v);
            }
          }
        }
      });
      if (minY === Infinity) return null;
      const pad =
        Math.max(Math.abs(minY), Math.abs(maxY)) *
        (CHART_CONSTANTS.Y_AXIS_PADDING_PERCENT / 100);
      const lower = minY - pad;
      return lower === maxY + pad
        ? null
        : [minY < 0 ? lower : Math.max(0, lower), maxY + pad];
    },
    [selectedTarget],
  );

  const showMedian = intervalVisibility?.median ?? true;
  const show50 = intervalVisibility?.ci50 ?? true;
  const show80 = intervalVisibility?.ci80 ?? true;
  const show95 = intervalVisibility?.ci95 ?? true;
  // ED visit targets are percentages; hospital admissions are counts
  const isPercentTarget = selectedTarget?.endsWith("pct") ?? true;
  const valueSuffix = isPercentTarget ? "%" : "";
  const valueDecimals = isPercentTarget ? 2 : 0;
  const formatValue = useCallback(
    (value) => Number(value).toFixed(valueDecimals),
    [valueDecimals],
  );

  const manualScaleTransform = useMemo(() => {
    if (normalizedChartScale !== "sqrt" && normalizedChartScale !== "log2") {
      return null;
    }
    return (value) => transformValueForScale(value, normalizedChartScale);
  }, [normalizedChartScale]);

  const includeLegendEntries = legendForExport || (showLegend && !isSmall);
  const {
    traces: projectionsData,
    rawYRange,
    hasForecastTraces,
  } = useQuantileForecastTraces({
    groundTruth,
    forecasts: drawnForecasts,
    selectedDates,
    selectedModels,
    colorSeed,
    modelColorFn,
    target: selectedTarget,
    groundTruthLabel,
    groundTruthValueFormat: `%{y:.${valueDecimals}f}`,
    valueSuffix,
    formatValue,
    modelLineWidth: isSmall ? 1.5 : 2,
    modelMarkerSize: isSmall ? 3 : 6,
    groundTruthLineWidth: isSmall
      ? COMPACT_GROUND_TRUTH_LINE_WIDTH
      : GROUND_TRUTH_LINE_WIDTH,
    groundTruthMarkerSize: isSmall ? 2 : GROUND_TRUTH_MARKER_SIZE,
    groundTruthColor: getChartInk(colorScheme).text,
    showLegendForFirstDate: includeLegendEntries,
    fillMissingQuantiles: true,
    showNowcasts,
    showMedian,
    show50,
    show80,
    show95,
    showOtherGroundTruthSeasons,
    viewType: "metrocast_forecasts",
    transformY: manualScaleTransform,
    groundTruthHoverFormatter: manualScaleTransform ? formatValue : null,
  });

  const showSampleModelLegend = includeLegendEntries && !hasForecastTraces;
  const { sampleTraces, sampleLegendTraces } = useMemo(() => {
    if (!showSampleTrajectories || !sampleTrajectories) {
      return { sampleTraces: [], sampleLegendTraces: [] };
    }
    const legendColors = new Map();
    const traces = selectedDates.flatMap((date) =>
      selectedModels.flatMap((model) => {
        const group = sampleTrajectories[date]?.[selectedTarget]?.[model];
        if (!group?.samples.length) return [];

        const visibleDates = new Set(
          getVisiblePredictions(
            forecasts?.[date]?.[selectedTarget]?.[model]?.predictions,
            date,
            showNowcasts,
          ).map((prediction) => prediction.date),
        );
        const indices = group.dates.flatMap((endDate, index) =>
          visibleDates.has(endDate) ? [index] : [],
        );
        if (!indices.length) return [];

        const color = modelColorFn
          ? modelColorFn(model)
          : getModelStyle(model, { shownModels: selectedModels, colorSeed })
              .color;
        if (showSampleModelLegend) legendColors.set(model, color);
        const dates = indices.map((index) => group.dates[index]);
        return group.samples.map((sample) => {
          const values = indices.map((index) => sample[index]);
          return {
            type: "scatter",
            mode: dates.length === 1 ? "markers" : "lines",
            x: dates,
            y: values,
            customdata: values,
            line: { color, width: 1 },
            marker: { color, size: 4 },
            opacity: 0.2,
            name: "Sample trajectories",
            legendgroup: hasForecastTraces ? "sample-trajectories" : model,
            showlegend: false,
            hovertemplate: `${model} (${date})<br>%{x|%b %d}: %{customdata:.${valueDecimals}f}${valueSuffix}<extra></extra>`,
          };
        });
      }),
    );
    if (traces.length && !showSampleModelLegend) traces[0].showlegend = true;

    // Use a solid legend swatch for each model's translucent trajectories.
    const sampleLegendTraces = Array.from(legendColors, ([model, color]) => ({
      type: "scatter",
      mode: "lines",
      x: [null],
      y: [null],
      name: model,
      legendgroup: model,
      line: { color, width: 2 },
      showlegend: true,
      hoverinfo: "skip",
    }));
    return { sampleTraces: traces, sampleLegendTraces };
  }, [
    showSampleTrajectories,
    showSampleModelLegend,
    hasForecastTraces,
    sampleTrajectories,
    colorSeed,
    modelColorFn,
    selectedDates,
    selectedModels,
    selectedTarget,
    forecasts,
    showNowcasts,
    valueDecimals,
    valueSuffix,
  ]);

  const defRange = useMemo(() => getRange(), [getRange]);

  // On the main chart: click to add a forecast date, drag a line to move it
  const { containerRef, displayDates, draggingDate } = useForecastDateDrag({
    selectedDates,
    lineOffsetDays: FORECAST_LINE_OFFSET_DAYS,
    enabled: !isSmall,
    onBeforeCommit: (gd) => {
      const range = gd?._fullLayout?.xaxis?.range;
      if (!xAxisRange && range) setXAxisRange([...range]);
    },
  });

  // The peak forecast of each long-term model: a marker at the median peak
  // size in the median peak week, whiskers for their 50%, 80%, and 95% intervals.
  // Taken over whole sample seasons, so it sits above the median line's high
  // point (the median of each week is not the median of the peaks).
  const peakTraces = useMemo(() => {
    if (!showPeaks || !locationData?.peaks) return [];
    return buildPeakForecastTraces({
      peaks: locationData.peaks,
      selectedModels,
      selectedDates,
      colorSeed,
      modelColorFn,
      showMedian,
      show50,
      show80,
      show95,
      sizeTarget: `peak ${selectedTarget}`,
      weekTarget: `peak week ${selectedTarget}`,
      sizeLabel: "Peak size",
      formatValue: (value) => `${value.toFixed(valueDecimals)}${valueSuffix}`,
      // Its own legend entry when the model's weekly quantiles are hidden
      showLegendEntry: peakOnlyModels.size > 0,
      compact: isSmall,
    });
  }, [
    showPeaks,
    locationData?.peaks,
    selectedModels,
    selectedDates,
    colorSeed,
    modelColorFn,
    showMedian,
    show50,
    show80,
    show95,
    selectedTarget,
    valueDecimals,
    valueSuffix,
    isSmall,
    peakOnlyModels,
  ]);

  // Overlays use the same y-scale as the forecasts: samples below them,
  // peak markers and extra traces on top
  const plotData = useMemo(() => {
    const above = [
      ...peakTraces,
      ...(extraTraces ?? []),
      ...surveillanceTraces,
    ];
    if (!sampleTraces.length && !above.length) return projectionsData;
    const scaleTraces = (traces) =>
      manualScaleTransform
        ? traces.map((trace) => ({
            ...trace,
            y: trace.y.map(manualScaleTransform),
          }))
        : traces;
    return [
      ...scaleTraces(sampleTraces),
      ...projectionsData,
      ...sampleLegendTraces,
      ...scaleTraces(above),
    ];
  }, [
    projectionsData,
    sampleTraces,
    sampleLegendTraces,
    peakTraces,
    extraTraces,
    surveillanceTraces,
    manualScaleTransform,
  ]);

  // Samples and peak whiskers can reach past the forecast bands (legend-only
  // traces carry a null y and are left out)
  const overlayYRange = useMemo(
    () =>
      getYRangeFromTraces(
        [...sampleTraces, ...peakTraces].filter((trace) =>
          trace.y.every((v) => v !== null && v !== undefined),
        ),
      ),
    [sampleTraces, peakTraces],
  );
  const forecastRawRange =
    rawYRange && overlayYRange
      ? [
          Math.min(rawYRange[0], overlayYRange[0]),
          Math.max(rawYRange[1], overlayYRange[1]),
        ]
      : (rawYRange ?? overlayYRange);
  const rawRange = extendSurveillanceYRange(
    forecastRawRange,
    surveillanceTraces,
  );

  const yAxisRange = useMemo(() => {
    const range = xAxisRange || defRange;
    return calculateYRange(plotData, range);
  }, [plotData, xAxisRange, defRange, calculateYRange]);

  const hasForecasts =
    hasForecastTraces || peakTraces.length > 0 || sampleTraces.length > 0;
  const showNoForecastMessage =
    !hasForecasts &&
    !showMedian &&
    !show50 &&
    !show80 &&
    !show95 &&
    !showSampleTrajectories;
  const base = getBaseChartLayout(colorScheme, { compact: isSmall });
  const isTransformedScale =
    normalizedChartScale === "sqrt" || normalizedChartScale === "log2";
  const longName = targetDisplayNameMap[selectedTarget];

  const displayedTraces = useMemo(
    () =>
      hiddenLegendGroups
        ? plotData.map((trace) => ({
            ...trace,
            visible: hiddenLegendGroups.has(legendKey(trace))
              ? "legendonly"
              : true,
          }))
        : plotData,
    [plotData, hiddenLegendGroups],
  );

  const syncLegend = useCallback(
    ([{ visible }, indices]) => {
      if (visible === undefined) return;
      setHiddenLegendGroups((previous) => {
        const next = new Set(previous);
        indices.forEach((index, i) => {
          const key = legendKey(plotData[index]);
          const visibility = Array.isArray(visible) ? visible[i] : visible;
          if (visibility === "legendonly") next.add(key);
          else if (visibility === true) next.delete(key);
        });
        return next;
      });
    },
    [plotData, setHiddenLegendGroups],
  );

  const PlotContent = (
    <>
      {title && (
        <Text
          fw={600}
          size="sm"
          mb={4}
          ta="left"
          className="respilens-metro-tile-title"
        >
          {title}
        </Text>
      )}

      {showNoForecastMessage && (
        <Box
          style={{
            position: "absolute",
            top: 40,
            left: 0,
            right: 0,
            zIndex: 1,
            pointerEvents: "none",
          }}
        >
          <Center>
            <Text size="xs" c="dimmed" fs="italic">
              No forecast data for selection
            </Text>
          </Center>
        </Box>
      )}

      <Plot
        style={{
          width: "100%",
          height: isSmall ? tileHeight : MAIN_PLOT_HEIGHT,
          minHeight: isSmall ? undefined : 340,
          opacity: hasForecasts || surveillanceTraces.length ? 1 : 0.6,
        }}
        data={displayedTraces}
        onRestyle={setHiddenLegendGroups ? syncLegend : undefined}
        layout={{
          ...base,
          // Full size: same frame as the other forecast charts
          margin: isSmall
            ? { l: 45, r: 12, t: 10, b: 30 }
            : { l: 64, r: 30, t: 36, b: 30 },
          showlegend: showLegend && !isSmall,
          dragmode: false,
          xaxis: {
            ...base.xaxis,
            range: copyRange(xAxisRange || defRange),
            ...(isSmall && { nticks: 4 }),
            ...(!isSmall && { rangeselector: getRangeSelector(colorScheme) }),
            rangeslider: {
              ...RANGESLIDER_STYLE,
              visible: !isSmall,
              range: isSmall
                ? undefined
                : extendSurveillanceXRange(
                    extendSliderRangeForHistoricalSeasons(
                      getRange(true),
                      projectionsData,
                    ),
                    surveillanceTraces,
                  ),
            },
          },
          yaxis: {
            ...base.yaxis,
            ...getScaleYAxis({
              scale: normalizedChartScale,
              rawRange,
              range: yAxisRange,
              title: isSmall
                ? undefined
                : targetYAxisLabelMap[longName] ||
                  longName ||
                  selectedTarget ||
                  "Value",
              formatValue: (value) =>
                `${value.toFixed(valueDecimals)}${valueSuffix}`,
            }),
            tickformat: isTransformedScale ? undefined : `.${valueDecimals}f`,
            ticksuffix: isTransformedScale ? undefined : valueSuffix,
          },
          hovermode: isSmall ? false : "closest",
          hoverlabel: {
            namelength: -1,
          },
          ...getForecastDateMarks(colorScheme, displayDates, draggingDate),
        }}
        config={{ ...PLOT_CONFIG, staticPlot: isSmall }}
        onRelayout={(e) => {
          const newRange = getRelayoutXRange(e, plotData);
          if (
            newRange &&
            JSON.stringify(xAxisRange) !== JSON.stringify(newRange)
          ) {
            setXAxisRange(newRange);
          }
        }}
      />
      {showSampleTrajectories && !sampleTraces.length && (
        <Text size="xs" c="dimmed" role="status">
          No sample trajectories for the selected forecasts.
        </Text>
      )}
    </>
  );

  // Small city charts are tiles like the front page's: no card, a hairline
  // along the top, the title turning blue on hover (the whole tile opens the
  // city).
  return isSmall ? (
    <Box className="respilens-tile respilens-metro-tile">{PlotContent}</Box>
  ) : (
    <Box ref={containerRef} style={{ position: "relative" }}>
      {PlotContent}
    </Box>
  );
};

function MetroSubstatePlot({ nsspIds, ...cardProps }) {
  const { traces } = useSurveillanceSeries(
    "metrocast_forecasts",
    cardProps.selectedTarget,
    cardProps.locationData.metadata,
    nsspIds,
  );
  return <MetroPlotCard {...cardProps} surveillanceTraces={traces} />;
}

const MetroCastView = ({
  data,
  metadata,
  selectedDates,
  selectedModels,
  models,
  setSelectedModels,
  windowSize,
  getDefaultRange,
  selectedTarget,
  surveillancePicker,
  surveillanceTraces,
  selectedSurveillance = NO_OVERLAYS,
}) => {
  const { colorScheme } = useMantineColorScheme();
  const nsspIds = useMemo(
    () =>
      selectedSurveillance
        .filter(({ source, local }) => source === "NSSP" && local)
        .map(({ seriesId }) => seriesId),
    [selectedSurveillance],
  );
  const {
    handleLocationSelect,
    chartScale,
    intervalVisibility,
    showLegend,
    showNowcasts,
    showSampleTrajectories,
    showOtherGroundTruthSeasons,
    metrocastSpan,
    showLongTermQuantiles,
    colorSeed,
  } = useView();
  // Kept across locations (the view remounts while one loads); each target
  // has its own window
  const [xAxisRange, setXAxisRange] = usePersistentXRange(
    `metrocast:${selectedTarget}`,
  );
  useChartReset(() => setXAxisRange(null));
  // A new span starts from its default window
  const lastSpanRef = useRef(metrocastSpan);
  useEffect(() => {
    if (lastSpanRef.current === metrocastSpan) return;
    lastSpanRef.current = metrocastSpan;
    setXAxisRange(null);
  }, [metrocastSpan, setXAxisRange]);

  const stateName = data?.metadata?.location_name;
  const stateCode = METRO_STATE_MAP[stateName];
  const [hiddenLegendGroups, setHiddenLegendGroups] = useState(() => new Set());
  const forecasts = data?.forecasts;

  const activeModels = useMemo(() => {
    const activeModelSet = new Set();
    if (!forecasts || !selectedTarget || !selectedDates.length)
      return activeModelSet;
    selectedDates.forEach((date) => {
      const targetData = forecasts[date]?.[selectedTarget];
      if (targetData)
        Object.keys(targetData).forEach((m) => activeModelSet.add(m));
    });
    return activeModelSet;
  }, [forecasts, selectedDates, selectedTarget]);

  // Which spans each model covers on the selected dates. The long-term
  // ensemble also has weeks 0-3, but the short-term ensemble is the one for them.
  const modelTags = useMemo(() => {
    const spans = new Map();
    if (!forecasts || !selectedTarget) return spans;
    selectedDates.forEach((date) => {
      Object.entries(forecasts[date]?.[selectedTarget] || {}).forEach(
        ([model, forecast]) => {
          const horizons = Object.keys(forecast.predictions || {}).map(Number);
          const seen = spans.get(model) || {};
          spans.set(model, {
            short:
              seen.short || horizons.some((h) => h <= SHORT_TERM_MAX_HORIZON),
            long: seen.long || horizons.some((h) => h > SHORT_TERM_MAX_HORIZON),
          });
        },
      );
    });
    return new Map(
      [...spans].map(([model, { short, long }]) => {
        const longOnly =
          model === DATASETS.metrocast.longTermDefaultModel || !short;
        const tag = longOnly
          ? MODEL_TAGS.long
          : long
            ? MODEL_TAGS.both
            : MODEL_TAGS.short;
        return [model, tag];
      }),
    );
  }, [forecasts, selectedDates, selectedTarget]);

  const pendingModels = useMemo(
    () => getPendingModels(forecasts, selectedDates, selectedTarget),
    [forecasts, selectedDates, selectedTarget],
  );

  const { data: childData, loading: loadingChildren } = useAsyncData(
    stateCode && metadata?.locations
      ? async () => {
          const cityList = metadata.locations.filter((l) =>
            l.location_name.includes(`, ${stateCode}`),
          );
          const entries = await Promise.all(
            cityList.map((city) =>
              Promise.all([
                fetchJson(
                  getDataPath(
                    `flumetrocast/${city.abbreviation}_flu_metrocast.json`,
                  ),
                ),
                fetchPendingForecasts(
                  `flumetrocast/pending/${city.abbreviation}_flu_metrocast.json`,
                ),
              ]).then(
                ([json, pending]) => [
                  city.abbreviation,
                  mergePendingForecasts(json, pending),
                ],
                (e) => {
                  console.error(e);
                  return null;
                },
              ),
            ),
          );
          return Object.fromEntries(entries.filter(Boolean));
        }
      : null,
    [stateCode, metadata],
  );

  if (!selectedTarget)
    return (
      <Center h={300}>
        <Text>Please select a target.</Text>
      </Center>
    );

  const main = (
    <Stack gap="xl">
      <MetroPlotCard
        locationData={data}
        hiddenLegendGroups={hiddenLegendGroups}
        setHiddenLegendGroups={setHiddenLegendGroups}
        title={null}
        colorScheme={colorScheme}
        windowSize={windowSize}
        selectedTarget={selectedTarget}
        selectedModels={selectedModels}
        selectedDates={selectedDates}
        getDefaultRange={getDefaultRange}
        xAxisRange={xAxisRange}
        setXAxisRange={setXAxisRange}
        isSmall={false}
        chartScale={chartScale}
        intervalVisibility={intervalVisibility}
        showLegend={showLegend}
        showNowcasts={showNowcasts}
        showSampleTrajectories={showSampleTrajectories}
        showOtherGroundTruthSeasons={showOtherGroundTruthSeasons}
        span={metrocastSpan}
        showLongTermQuantiles={showLongTermQuantiles}
        colorSeed={colorSeed}
        surveillanceTraces={surveillanceTraces}
      />
      <Stack gap={2}>
        <ChartCaption forecastNote />
        {surveillancePicker}
        <ModelSelector
          models={models}
          selectedModels={selectedModels}
          setSelectedModels={setSelectedModels}
          colorSeed={colorSeed}
          activeModels={activeModels}
          pendingModels={pendingModels}
          modelInfo={metadata?.model_info}
          modelTags={modelTags}
          target={selectedTarget}
          showScores
          selectedDates={selectedDates}
          keyboardShortcut
        />
      </Stack>
    </Stack>
  );

  // A city: just its chart, like the other forecast pages
  if (!stateCode) return main;

  const tiles = loadingChildren
    ? []
    : Object.entries(childData ?? {}).map(([abbr, cityData]) => (
        <UnstyledButton
          key={abbr}
          className="respilens-metro-tile-cell"
          onClick={() => handleLocationSelect(abbr)}
          style={{ width: "100%", display: "block", minWidth: 0 }}
        >
          <MetroSubstatePlot
            nsspIds={nsspIds}
            locationData={cityData}
            hiddenLegendGroups={hiddenLegendGroups}
            title={cityData.metadata?.location_name}
            isSmall={true}
            colorScheme={colorScheme}
            windowSize={windowSize}
            selectedTarget={selectedTarget}
            selectedModels={selectedModels}
            selectedDates={selectedDates}
            getDefaultRange={getDefaultRange}
            xAxisRange={xAxisRange}
            setXAxisRange={setXAxisRange}
            chartScale={chartScale}
            intervalVisibility={intervalVisibility}
            showLegend={showLegend}
            showNowcasts={showNowcasts}
            showSampleTrajectories={showSampleTrajectories}
            showOtherGroundTruthSeasons={showOtherGroundTruthSeasons}
            span={metrocastSpan}
            showLongTermQuantiles={showLongTermQuantiles}
            colorSeed={colorSeed}
          />
        </UnstyledButton>
      ));

  return <MetroStateLayout main={main} tiles={tiles} />;
};

export default MetroCastView;
