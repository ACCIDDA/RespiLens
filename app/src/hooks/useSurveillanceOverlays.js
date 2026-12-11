import { useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { NSSP_COLUMN_LABELS } from "../config/datasets";
import { MODEL_COLORS } from "../theme/mantine";
import {
  NSSP_STATE_ABBREVIATION_TO_INFO,
  NSSP_STATE_NAME_TO_INFO,
} from "../utils/nsspGeo";
import { fetchJson, getDataPath } from "../utils/paths";
import {
  getSurveillanceOptions,
  getSeriesUnit,
  makeSurveillanceTrace,
  OVERLAY_VIEWS,
  SURVEILLANCE_PARAM,
} from "../utils/surveillanceOverlays";
import { useAsyncData } from "./useAsyncData";

const SOURCES = ["NHSN", "NSSP"];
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

async function loadSource(source, code, geography) {
  const directory = source.toLowerCase();
  const manifest = await loadManifest(directory);
  const nssp = source === "NSSP";
  const hasLocation = nssp
    ? manifest.locations.some(
        ([name, region]) => name === geography && region === "All",
      )
    : manifest.locations.includes(code);
  if (!hasLocation) return null;
  const locationId = nssp ? `${code}_All` : code;
  const data = await fetchJson(
    getDataPath(`${directory}/${locationId}_${directory}.json`),
  );
  return { source, geography, series: data.series };
}

async function loadSurveillance(code, geography) {
  const results = await Promise.allSettled(
    SOURCES.map((source) => loadSource(source, code, geography)),
  );
  return {
    code,
    sources: results.flatMap((result) =>
      result.status === "fulfilled" && result.value ? [result.value] : [],
    ),
    failed: results.some((result) => result.status === "rejected"),
  };
}

function getSurveillance(code, geography) {
  const key = `${code}:${geography}`;
  if (!requests.has(key)) {
    requests.set(
      key,
      loadSurveillance(code, geography).finally(() => requests.delete(key)),
    );
  }
  return requests.get(key);
}

export function useSurveillanceSeries(
  viewType,
  target,
  metadata,
  selectedIds,
  activated = false,
) {
  const unit =
    OVERLAY_VIEWS.has(viewType) && target ? getSeriesUnit(target) : null;
  const name = metadata?.location_name || "";
  const code =
    viewType === "metrocast_forecasts"
      ? NSSP_STATE_NAME_TO_INFO[name]?.abbreviation ||
        name.match(/, ([A-Z]{2})$/)?.[1]
      : metadata?.abbreviation;
  const geography = NSSP_STATE_ABBREVIATION_TO_INFO[code]?.name || name || code;
  const enabled = Boolean(unit && code && (activated || selectedIds.length));
  const { data, loading } = useAsyncData(
    enabled ? () => getSurveillance(code, geography) : null,
    [enabled, code, geography],
  );
  const loaded = Boolean(data && data.code === code);
  const options = useMemo(
    () =>
      loaded && unit
        ? getSurveillanceOptions(data.sources, unit, NSSP_COLUMN_LABELS)
        : [],
    [data, loaded, unit],
  );
  const selected = useMemo(() => {
    const byId = new Map(options.map((option) => [option.id, option]));
    return [...new Set(selectedIds)]
      .map((id) => byId.get(id))
      .filter(Boolean)
      .map((option, index) => ({
        ...option,
        color: MODEL_COLORS[index % MODEL_COLORS.length],
      }));
  }, [options, selectedIds]);
  const traces = useMemo(
    () => selected.map((item) => makeSurveillanceTrace(item, unit, item.color)),
    [selected, unit],
  );

  return {
    available: Boolean(unit && code),
    geography,
    options,
    selected,
    traces,
    loading: enabled && (loading || !loaded),
    failed: loaded && data.failed,
  };
}

export function useSurveillanceOverlays(viewType, target, metadata) {
  const [searchParams, setSearchParams] = useSearchParams();
  const [activated, setActivated] = useState(false);
  const selectedIds = useMemo(
    () => searchParams.getAll(SURVEILLANCE_PARAM),
    [searchParams],
  );
  const series = useSurveillanceSeries(
    viewType,
    target,
    metadata,
    selectedIds,
    activated,
  );

  function toggle(id) {
    setSearchParams(
      (previous) => {
        const next = new URLSearchParams(previous);
        const ids = next.getAll(SURVEILLANCE_PARAM);
        next.delete(SURVEILLANCE_PARAM);
        const updated = ids.includes(id)
          ? ids.filter((value) => value !== id)
          : [...ids, id];
        for (const value of updated) next.append(SURVEILLANCE_PARAM, value);
        return next;
      },
      { replace: true },
    );
  }

  return {
    ...series,
    toggle,
    activate: () => setActivated(true),
  };
}
