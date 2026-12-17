import { detectPathogen } from "../theme/pathogenColors.js";
import { getTracesXExtent } from "./plotRange.js";

export const SURVEILLANCE_PARAM = "surveillance";

// Peak intensity is measured against weekly flu admissions. Timing stays on the date axis.
export const FLU_PEAK_OBSERVED_TARGET = "wk inc flu hosp";

export const OVERLAY_VIEWS = new Set([
  "flu_forecasts",
  "flu_peak",
  "fludetailed",
  "covid_forecasts",
  "rsv_forecasts",
  "metrocast_forecasts",
]);

const getComparableUnit = (unit) =>
  unit === "percent" || unit === "proportion" ? "share" : unit;

export function getSeriesUnit(column) {
  const name = column.toLowerCase();
  if (name.startsWith("peak ")) return null;
  if (name.includes(" per 100") || name.includes(" rate")) return "rate";
  if (name.startsWith("number ") || name.startsWith("number_")) return "count";
  if (/\bprop(?:ortion)?\b/.test(name)) return "proportion";
  if (/\bpercent\b|\bpct\b|%|^percent_/.test(name)) return "percent";
  if (/^total\b|^cumulative\b|\bhosp(?: admits)?$/.test(name)) return "count";
  return null;
}

function convertSeriesValue(value, sourceUnit, axisUnit) {
  if (!Number.isFinite(value)) return null;
  if (sourceUnit === "proportion" && axisUnit === "percent") return value * 100;
  if (sourceUnit === "percent" && axisUnit === "proportion") return value / 100;
  return value;
}

// Older links contain only SOURCE:column and follow the forecast location.
export function resolveOverlayId(id, localLocation) {
  return /^(NHSN|NSSP):/.test(id) ? `${localLocation}|${id}` : id;
}

export function parseOverlayId(id) {
  const match = /^([A-Z]{2}(?:_\d+)?)\|((NHSN|NSSP):.+)$/.exec(id);
  if (!match) return null;
  const [, location, seriesId, source] = match;
  return { location, seriesId, source };
}

export function getSurveillanceOptions(sources, unit, nsspLabels) {
  return sources
    .flatMap(({ source, location, geography, series }) =>
      Object.keys(series || {}).flatMap((column) => {
        if (/\bcumulative\b/i.test(column)) return [];
        // An absolute change in a percent is measured in percentage points.
        if (/^absolute change in the percent\b/i.test(column)) return [];
        const sourceUnit = getSeriesUnit(column);
        const values = series[column];
        if (
          !sourceUnit ||
          (unit !== "mean" &&
            getComparableUnit(sourceUnit) !== getComparableUnit(unit)) ||
          !Array.isArray(values) ||
          !values.some(
            (value, index) =>
              Number.isFinite(value) && Boolean(series.dates?.[index]),
          )
        )
          return [];
        return [
          {
            id: `${location}|${source}:${column}`,
            seriesId: `${source}:${column}`,
            location,
            pathogen: detectPathogen(column) || "combined",
            source,
            geography,
            label:
              source === "NSSP" && nsspLabels[column]
                ? `Percent of ED visits due to ${nsspLabels[column]}`
                : column.trim().replace(/\bPedatric\b/i, "Pediatric"),
            dates: series.dates,
            values,
            sourceUnit,
          },
        ];
      }),
    )
    .sort(
      (a, b) =>
        a.source.localeCompare(b.source) || a.label.localeCompare(b.label),
    );
}

// Display order, with totals before age bands and capacity before occupancy.
const measureGroups = [
  ["Hospital admissions", /admissions(?!,)/i],
  ["Admissions by age", /admissions, /i],
  ["Hospitalized patients", /^(?!.*ICU).*hospitalized/i],
  ["ICU patients", /ICU patients|in the ICU/i],
  ["Inpatient bed capacity", /inpatient beds$/i],
  ["Inpatient bed occupancy", /inpatient beds occupied/i],
  ["ICU bed capacity", /ICU beds$/i],
  ["ICU bed occupancy", /ICU beds occupied/i],
  ["Emergency department visits", /ED visits/i],
  ["Hospitals reporting (count)", /^number hospitals reporting/i],
  ["Hospitals reporting (%)", /^percent hospitals reporting/i],
  ["Other measures", /.*/],
];

function populationOrder({ label }) {
  const age = label.match(/(\d+)(?:-\d+|\+) years/i);
  if (age) return Number(age[1]);
  if (/unknown age/i.test(label)) return Infinity;
  if (/adult/i.test(label)) return 1;
  if (/pediatric/i.test(label)) return 2;
  return 0;
}

export function groupSurveillanceMeasures(options, pathogen, query = "") {
  const groups = measureGroups.map(([title, pattern]) => ({
    title,
    pattern,
    items: [],
  }));
  const search = query.trim().toLowerCase();
  for (const option of options) {
    if (option.pathogen !== pathogen) continue;
    // Reporting labels also contain the name of a clinical measure.
    const reporting = /^(number|percent) hospitals reporting/i.test(
      option.label,
    );
    const group = groups.find(
      ({ title, pattern }) =>
        (!reporting || title.startsWith("Hospitals reporting")) &&
        pattern.test(option.label),
    );
    if (`${group.title} ${option.label}`.toLowerCase().includes(search)) {
      group.items.push(option);
    }
  }
  return groups
    .filter((group) => group.items.length)
    .map(({ title, items }) => ({
      title,
      items: items.sort((a, b) => populationOrder(a) - populationOrder(b)),
    }));
}

export function makeSurveillanceTrace(option, unit, color) {
  if (unit === "mean") unit = option.sourceUnit;
  const y = option.values.map((value) =>
    convertSeriesValue(value, option.sourceUnit, unit),
  );
  const suffix = unit === "percent" ? "%" : "";
  const digits = unit === "proportion" ? 4 : 2;
  return {
    type: "scatter",
    mode: "lines+markers",
    name: `${option.geography} · ${option.source} · ${option.label}`,
    legendgroup: option.id,
    x: option.dates.slice(),
    y,
    line: { color, dash: "dot", width: 2 },
    marker: {
      color,
      size: 5,
      symbol: option.symbol ? `${option.symbol}-open` : "square-open",
    },
    customdata: y.map((value) =>
      value === null
        ? ""
        : `${value.toLocaleString(undefined, { maximumFractionDigits: digits })}${suffix}`,
    ),
    hovertemplate:
      "%{fullData.name}<br>Week ending %{x|%b %d, %Y}<br>%{customdata}<extra></extra>",
  };
}

// Use the overlap of observed date ranges, independent of zoom or forecast
// horizon. As in Chromantis, fall back to the full series for empty windows.
export function divideByMean(groundTruth, target, traces) {
  const series = [
    { x: groundTruth?.dates ?? [], y: groundTruth?.[target] ?? [] },
    ...traces,
  ];
  const points = series.map(({ x, y }) =>
    y.flatMap((value, index) =>
      Number.isFinite(value) && x[index] ? [[x[index], value]] : [],
    ),
  );
  let start = "";
  let end = "9999";
  for (const values of points) {
    if (!values.length) continue;
    if (values[0][0] > start) start = values[0][0];
    if (values.at(-1)[0] < end) end = values.at(-1)[0];
  }
  const commonWindow = start && start <= end ? [start, end] : null;
  const [divisor, ...means] = points.map((values) => {
    const common = values.filter(([date]) => date >= start && date <= end);
    const sample = common.length ? common : values;
    if (!sample.length) return 1;
    const mean =
      sample.reduce((sum, [, value]) => sum + value, 0) / sample.length;
    return mean > 0 ? mean : 1;
  });
  return {
    divisor,
    commonWindow,
    meanTitle: commonWindow
      ? `Value ÷ mean over ${start} – ${end}`
      : "Value ÷ series mean",
    overlays: traces.map((trace, index) => ({
      ...trace,
      y: trace.y.map((value) =>
        Number.isFinite(value) ? value / means[index] : null,
      ),
    })),
  };
}

// Fit observations to the visible part of the common window. Forecasts
// (including intervals and samples) must still fit beyond the last report.
export function forecastYRange(
  traces,
  range,
  paddingPercent,
  commonWindow,
  observed,
  overlays,
) {
  if (!range) return null;
  const [start, end] = range.map((date) => new Date(date).getTime());
  const history = new Set([observed, ...overlays]);
  let low = Infinity,
    high = -Infinity;
  let sharedLow = Infinity,
    sharedHigh = -Infinity;
  let hasSharedObservation = false;
  for (const trace of traces) {
    if (!trace.x || !trace.y) continue;
    const historical = history.has(trace);
    trace.x.forEach((date, index) => {
      const value = trace.y[index];
      if (!Number.isFinite(value)) return;
      const time = new Date(date).getTime();
      if (!(time >= start && time <= end)) return;
      low = Math.min(low, value);
      high = Math.max(high, value);
      if (!commonWindow) return;
      if (historical) {
        if (date < commonWindow[0] || date > commonWindow[1]) return;
        hasSharedObservation = true;
      }
      sharedLow = Math.min(sharedLow, value);
      sharedHigh = Math.max(sharedHigh, value);
    });
  }
  if (low === Infinity) return null;
  if (hasSharedObservation) {
    low = Math.min(0, sharedLow);
    high = sharedHigh;
  }
  const padding =
    (Math.max(Math.abs(low), Math.abs(high)) * paddingPercent) / 100;
  const lower = low < 0 ? low - padding : Math.max(0, low - padding);
  return lower === high + padding ? null : [lower, high + padding];
}

export function extendSurveillanceXRange(range, overlays) {
  if (!range || !overlays.length) return range;
  const extent = getTracesXExtent(overlays);
  if (!extent) return range;
  return [
    extent[0] < range[0] ? extent[0] : range[0],
    extent[1] > range[1] ? extent[1] : range[1],
  ];
}

export function extendSurveillanceYRange(range, overlays) {
  let low = range?.[0] ?? Infinity;
  let high = range?.[1] ?? -Infinity;
  for (const { y } of overlays) {
    for (const value of y) {
      if (!Number.isFinite(value)) continue;
      low = Math.min(low, value);
      high = Math.max(high, value);
    }
  }
  return low === Infinity ? null : [low, high];
}
