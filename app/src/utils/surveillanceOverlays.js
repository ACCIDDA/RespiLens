import { detectPathogen } from "../theme/pathogenColors.js";
import { getTracesXExtent } from "./plotRange.js";

export const SURVEILLANCE_PARAM = "surveillance";

export const OVERLAY_VIEWS = new Set([
  "flu_forecasts",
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
        if (
          source === "NHSN" &&
          /^(number|percent) hospitals reporting\b/i.test(column.trim())
        )
          return [];
        // An absolute change in a percent is measured in percentage points.
        if (/^absolute change in the percent\b/i.test(column)) return [];
        const sourceUnit = getSeriesUnit(column);
        const values = series[column];
        if (
          !sourceUnit ||
          getComparableUnit(sourceUnit) !== getComparableUnit(unit) ||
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
    const group = groups.find(({ pattern }) => pattern.test(option.label));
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
