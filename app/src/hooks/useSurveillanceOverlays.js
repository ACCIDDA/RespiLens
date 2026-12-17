import { useEffect, useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { NSSP_COLUMN_LABELS } from "../config/datasets";
import { MODEL_COLORS } from "../theme/mantine";
import { assignSeriesStyles } from "../theme/pathogenColors";
import {
  getMetrocastHsaLocation,
  NSSP_STATE_ABBREVIATION_TO_INFO,
  NSSP_STATE_NAME_TO_INFO,
  NSSP_STATE_INFO,
} from "../utils/nsspGeo";
import { fetchJson, getDataPath } from "../utils/paths";
import {
  divideByMean,
  getSurveillanceOptions,
  getSeriesUnit,
  makeSurveillanceTrace,
  OVERLAY_VIEWS,
  parseOverlayId,
  resolveOverlayId,
  SURVEILLANCE_PARAM,
} from "../utils/surveillanceOverlays";
import { transformValueForScale } from "../utils/scaleUtils";
import { useAsyncData } from "./useAsyncData";

const manifests = new Map();
const requests = new Map();

function loadManifest(directory) {
  if (!manifests.has(directory)) {
    manifests.set(
      directory,
      fetchJson(getDataPath(`${directory}/metadata.json`)).catch((error) => {
        manifests.delete(directory);
        throw error;
      }),
    );
  }
  return manifests.get(directory);
}

async function loadSource(source, location) {
  const [code, region = "All"] = location.split("_");
  const state = NSSP_STATE_ABBREVIATION_TO_INFO[code];
  if (!state) return null;
  const directory = source.toLowerCase();
  const manifest = await loadManifest(directory);
  const nssp = source === "NSSP";
  const hasLocation = nssp
    ? manifest.locations.some(
        ([name, id]) => name === state.name && String(id) === region,
      )
    : region === "All" && manifest.locations.includes(code);
  if (!hasLocation) return null;
  const locationId = nssp ? `${code}_${region}` : code;
  const data = await fetchJson(
    getDataPath(`${directory}/${locationId}_${directory}.json`),
  );
  return {
    source,
    location,
    geography: region === "All" ? state.name : `${state.name} · HSA ${region}`,
    series: data.series,
  };
}

// Share requests between the picker and chart, keeping recent locations handy.
function getSource(key) {
  if (!requests.has(key)) {
    if (requests.size >= 16) requests.delete(requests.keys().next().value);
    const [source, location] = key.split("|");
    requests.set(
      key,
      loadSource(source, location).catch((error) => {
        requests.delete(key);
        throw error;
      }),
    );
  }
  return requests.get(key);
}

function useOptions(keys, unit) {
  const key = [...new Set(keys)].sort().join(",");
  const { data, loading } = useAsyncData(
    key
      ? async () => {
          const results = await Promise.allSettled(
            key.split(",").map(getSource),
          );
          return {
            key,
            sources: results.flatMap((result) =>
              result.status === "fulfilled" && result.value
                ? [result.value]
                : [],
            ),
            failed: results.some((result) => result.status === "rejected"),
          };
        }
      : null,
    [key],
  );
  const current = data?.key === key;
  const options = useMemo(
    () =>
      unit && data
        ? getSurveillanceOptions(data.sources, unit, NSSP_COLUMN_LABELS)
        : [],
    [data, unit],
  );
  return {
    options,
    loading: Boolean(key && (loading || !current)),
    failed: current && data.failed,
  };
}

function localLocationFor(viewType, metadata) {
  if (viewType !== "metrocast_forecasts") return metadata?.abbreviation;
  const name = metadata?.location_name;
  return (
    getMetrocastHsaLocation(metadata) ||
    NSSP_STATE_NAME_TO_INFO[name]?.abbreviation ||
    name?.match(/, ([A-Z]{2})$/)?.[1]
  );
}

const meanEnabled = (params) => params.get("divideByMean") !== "0";

export function useSurveillanceScale(groundTruth, target, traces, scale) {
  const [params] = useSearchParams();
  const normalized = meanEnabled(params) && traces.length > 0;
  return useMemo(() => {
    const { divisor, overlays, commonWindow, meanTitle } = normalized
      ? divideByMean(groundTruth, target, traces)
      : { divisor: 1, overlays: traces };
    const manual = scale === "sqrt" || scale === "log2";
    const transformY =
      normalized || manual
        ? (value) =>
            value == null
              ? value
              : transformValueForScale(value / divisor, scale)
        : null;
    const plottedOverlays = manual
      ? overlays.map((trace) => ({
          ...trace,
          y: trace.y.map((value) => transformValueForScale(value, scale)),
        }))
      : overlays;
    return {
      meanTitle,
      commonWindow,
      transformY,
      plottedOverlays,
      overlays,
      divisor,
    };
  }, [groundTruth, target, traces, scale, normalized]);
}

export function useSurveillanceSeries(viewType, target, metadata, selectedIds) {
  const [params] = useSearchParams();
  const targetUnit =
    OVERLAY_VIEWS.has(viewType) && target ? getSeriesUnit(target) : null;
  const unit = targetUnit && meanEnabled(params) ? "mean" : targetUnit;
  const localLocation = localLocationFor(viewType, metadata);
  const ids = useMemo(
    () => [
      ...new Set(selectedIds.map((id) => resolveOverlayId(id, localLocation))),
    ],
    [selectedIds, localLocation],
  );
  const keys = unit
    ? ids.flatMap((id) => {
        const parsed = parseOverlayId(id);
        return parsed ? [`${parsed.source}|${parsed.location}`] : [];
      })
    : [];
  const { options, loading, failed } = useOptions(keys, unit);
  const selected = useMemo(() => {
    const byId = new Map(options.map((option) => [option.id, option]));
    const items = ids.map((id) => byId.get(id)).filter(Boolean);
    const styles = assignSeriesStyles(
      items.filter((item) => item.source === "NSSP").map((item) => item.id),
    );
    return items.map((option, index) => ({
      ...option,
      local: option.location === localLocation,
      color:
        styles[option.id]?.color ?? MODEL_COLORS[index % MODEL_COLORS.length],
      symbol: styles[option.id]?.symbol,
    }));
  }, [options, ids, localLocation]);
  const traces = useMemo(
    () => selected.map((item) => makeSurveillanceTrace(item, unit, item.color)),
    [selected, unit],
  );
  return { localLocation, unit, selected, traces, loading, failed };
}

export function useSurveillanceOverlays(viewType, target, metadata) {
  // Location changes can remount the entire chart, including its picker.
  const [expanded, setExpanded] = useState(false);
  useEffect(() => {
    setExpanded(false);
  }, [viewType]);

  const [searchParams, setSearchParams] = useSearchParams();
  const selectedIds = useMemo(
    () => searchParams.getAll(SURVEILLANCE_PARAM),
    [searchParams],
  );
  const series = useSurveillanceSeries(viewType, target, metadata, selectedIds);
  const { unit, localLocation } = series;
  function setDivideByMean(enabled) {
    const next = new URLSearchParams(searchParams);
    if (enabled) next.delete("divideByMean");
    else next.set("divideByMean", "0");
    setSearchParams(next, { replace: true });
  }

  function toggle(id) {
    setSearchParams(
      (previous) => {
        const next = new URLSearchParams(previous);
        const ids = next.getAll(SURVEILLANCE_PARAM);
        next.delete(SURVEILLANCE_PARAM);
        const remaining = ids.filter(
          (value) => resolveOverlayId(value, localLocation) !== id,
        );
        if (remaining.length === ids.length) remaining.push(id);
        for (const value of remaining) next.append(SURVEILLANCE_PARAM, value);
        return next;
      },
      { replace: true },
    );
  }

  return {
    ...series,
    divideByMean: meanEnabled(searchParams),
    setDivideByMean,
    available: Boolean(unit),
    toggle,
    expanded,
    setExpanded,
  };
}

export function useSurveillancePicker({ unit, localLocation }, active) {
  const [browsing, setBrowsing] = useState(null);
  const [preferredSource, setSource] = useState("NHSN");
  const shares = unit === "mean" || unit === "percent" || unit === "proportion";
  const { data: manifest, error } = useAsyncData(
    active && shares ? () => loadManifest("nssp") : null,
    [active, shares],
  );
  const locations = useMemo(() => {
    const states = NSSP_STATE_INFO.map(({ name, abbreviation }) => ({
      value: abbreviation,
      label: `${name} (${abbreviation})`,
    }));
    if (!shares || !manifest) return states;
    const regions = manifest.locations.flatMap(([name, region]) => {
      const code = NSSP_STATE_NAME_TO_INFO[name]?.abbreviation;
      return code && region !== "All"
        ? [
            {
              value: `${code}_${region}`,
              label: `${name} (${code}) · HSA ${region}`,
            },
          ]
        : [];
    });
    return [...states, ...regions];
  }, [manifest, shares]);
  const preferred = browsing || localLocation;
  // Avoid showing statewide NHSN data while resolving a local HSA.
  const resolvingArea =
    shares && preferred?.includes("_") && !manifest && !error;
  const state = preferred?.split("_")[0];
  const location =
    resolvingArea || locations.some((item) => item.value === preferred)
      ? preferred
      : NSSP_STATE_ABBREVIATION_TO_INFO[state]
        ? state
        : "US";
  // Health service areas are only published by NSSP.
  const source = location.includes("_")
    ? "NSSP"
    : shares
      ? preferredSource
      : "NHSN";
  const picker = useOptions(
    active && unit && !resolvingArea ? [`${source}|${location}`] : [],
    unit,
  );

  return {
    ...picker,
    loading: resolvingArea || picker.loading,
    source,
    setSource,
    shares,
    locations,
    location,
    setLocation: setBrowsing,
    failed: picker.failed || Boolean(error),
  };
}
