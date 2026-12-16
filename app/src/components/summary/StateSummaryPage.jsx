import { DEFAULT_INTERVAL_DEFINITIONS } from "../../config/forecastIntervals";
import {
  Fragment,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import {
  Accordion,
  Alert,
  Anchor,
  Button,
  ActionIcon,
  CloseButton,
  Badge,
  Box,
  Center,
  Container,
  Group,
  Loader,
  Paper,
  Popover,
  Select,
  SimpleGrid,
  Stack,
  Switch,
  Tabs,
  Text,
  Title,
  Tooltip,
  Transition,
  useMantineColorScheme,
} from "@mantine/core";
import {
  IconAdjustmentsHorizontal,
  IconAlertTriangle,
  IconArrowLeft,
  IconChevronLeft,
  IconChevronRight,
  IconCircleCheck,
  IconClock,
  IconDownload,
  IconMail,
  IconMapPin,
} from "@tabler/icons-react";
import Seo from "../Seo";
import NotFoundPage from "../NotFoundPage";
import AboutHubOverlay from "../AboutHubOverlay";
import LastFetched from "../LastFetched";
import { FORECAST_NOTE } from "../ChartCaption";
import { getChartAbout } from "../../config/aboutHubs";
import { MetroPlotCard } from "../views/MetroCastView";
import ForecastChartControls from "../controls/ForecastChartControls";
import { useView } from "../../hooks/useView";
import { useAsyncData } from "../../hooks/useAsyncData";
import { fetchJson, getDataPath } from "../../utils/paths";
import { buildPeakForecastTraces } from "../../utils/peakForecastTraces";
import {
  fetchNsspCountiesGeoJson,
  fetchNsspStatesGeoJson,
} from "../../utils/nsspGeo";
import {
  DistrictComparison,
  Dot,
  FOCUS_COLOR,
  PEER_COLOR,
  REFERENCE_COLOR,
  StateComparison,
} from "./SummaryComparison";
import SummaryPlotDownload from "./SummaryPlotDownload";
import { downloadDistrictForecastsPdf } from "./downloadDistrictForecastsPdf";
import { getModelColor } from "../../config";
import { STATE_OPTIONS, SUMMARY_STATES } from "./summaryStates";
import { shiftDateStringByDays as shift } from "../../constants/chart";
import {
  describeSeries,
  peakSentence,
  seriesSentence,
} from "./summaryNarrative";

const FLUSIGHT = "FluSight-ensemble";
// MetroCast's two ensembles share a flu chart: the 4-week one (named
// _short, or _mean last season) and the one through the end of the season
const MC_4WK = "MetroCast ensemble (4 weeks)";
const MC_SEASON = "MetroCast ensemble (full season)";
const METROCAST_ENSEMBLES = {
  [MC_4WK]: ["epiENGAGE-ensemble_short", "epiENGAGE-ensemble_mean"],
  [MC_SEASON]: ["epiENGAGE-ensemble_long"],
};
const COLORS = {
  [FLUSIGHT]: "#0d8ae6",
  [MC_4WK]: "#3f51b5",
  [MC_SEASON]: "#f08c00",
};
const colorOf = (model) => COLORS[model] ?? getModelColor(model);

// The ensembles the page shows, under their hub names
const ENSEMBLES = [
  FLUSIGHT,
  ...Object.values(METROCAST_ENSEMBLES).flat(),
  "CovidHub-ensemble",
  "RSVHub-ensemble",
];

const FLU_ED = "Flu ED visits pct";
// Same NSSP signal as MetroCast's, as a proportion instead of a percent
const FLU_ED_FLUSIGHT = "wk inc flu prop ed visits";
const FLU_HOSP = "wk inc flu hosp";
// MetroCast's California target: NHSN admissions, as FluSight's
const FLU_HOSP_MC = "Flu hosp admits";
const METROCAST_TARGETS = [FLU_ED, FLU_HOSP_MC];

// COVID-19 and RSV: one hub each, same two targets as FluSight
const OTHER_HUBS = [
  {
    key: "covid",
    label: "COVID-19",
    hubName: "COVID-19 Forecast Hub",
    ensemble: "CovidHub-ensemble",
    edTarget: "wk inc covid prop ed visits",
    edKey: "COVID ED visits pct",
    hospTarget: "wk inc covid hosp",
  },
  {
    key: "rsv",
    label: "RSV",
    hubName: "RSV Forecast Hub",
    ensemble: "RSVHub-ensemble",
    edTarget: "wk inc rsv prop ed visits",
    edKey: "RSV ED visits pct",
    hospTarget: "wk inc rsv hosp",
  },
];

// Where the data comes from: each source's About window (the forecast
// pages') and its "last fetched" time
const SOURCES = {
  flusight: { about: "flu_forecasts", meta: "flusight/metadata.json" },
  metrocast: {
    about: "metrocast_forecasts",
    meta: "flumetrocast/metadata.json",
  },
  covid: { about: "covid_forecasts", meta: "covid19forecasthub/metadata.json" },
  rsv: { about: "rsv_forecasts", meta: "rsvforecasthub/metadata.json" },
};

// The charts' titles in the contents row
const CHART_SHORT_TITLES = {
  "Emergency department visits": "ED visits",
};

const RATE_CHANGE_LABELS = {
  large_decrease: "Large decrease",
  decrease: "Decrease",
  stable: "Stable",
  increase: "Increase",
  large_increase: "Large increase",
};

const WEEKS_BEFORE = 20;
const WEEKS_AFTER = 5;
// ED visits are percents, admissions counts; below `floor` changes are noise
const PERCENT = { format: (v) => `${v.toFixed(2)}%`, floor: 0.2, step: 0.01 };
const COUNT = {
  format: (v) => Math.round(v).toLocaleString(),
  floor: 10,
  step: 1,
};

const formatDate = (date) =>
  new Date(`${date}T00:00:00`).toLocaleDateString(undefined, {
    month: "short",
    day: "numeric",
    year: "numeric",
  });

// Both MetroCast ensembles a date has, under their display names
const metrocastEnsembles = (targetData) =>
  Object.fromEntries(
    Object.entries(METROCAST_ENSEMBLES).map(([label, names]) => [
      label,
      targetData?.[names.find((m) => targetData?.[m])],
    ]),
  );

// The target a MetroCast location forecasts: ED visits, or hospital
// admissions (California)
const metrocastTarget = (locationData) =>
  METROCAST_TARGETS.find((t) => locationData?.ground_truth?.[t]);

// MetroCast's full-season peak forecast (size and week, from its sample
// seasons) of `target` on a date, under its display name, in the shape of
// `peaks` for a chart of target `as`
const metrocastSeasonPeaks = (peaks, date, target, as = target) => {
  const pick = (t) => {
    const models = peaks?.[date]?.[t];
    const name = METROCAST_ENSEMBLES[MC_SEASON].find((m) => models?.[m]);
    return name && models[name];
  };
  const size = pick(`peak ${target}`);
  const week = pick(`peak week ${target}`);
  if (!size || !week) return null;
  return {
    [date]: {
      [`peak ${as}`]: { [MC_SEASON]: size },
      [`peak week ${as}`]: { [MC_SEASON]: week },
    },
  };
};

// Both MetroCast ensembles' sample trajectories of `target` on a date, under
// their display names, in the shape of `sample_trajectories` for a chart of
// target `as`
const metrocastSamples = (samples, date, target, as = target) => {
  const byModel = samples?.[date]?.[target];
  const found = Object.fromEntries(
    Object.entries(METROCAST_ENSEMBLES)
      .map(([label, names]) => [
        label,
        byModel?.[names.find((m) => byModel?.[m])],
      ])
      .filter(([, group]) => group),
  );
  return Object.keys(found).length ? { [date]: { [as]: found } } : null;
};

// One series from two sources, the second's values winning on shared weeks
// (MetroCast's copy of NHSN admissions is the more recent one)
const mergeGroundTruth = (base, key, extra, extraKey) => {
  const values = new Map(
    (base?.dates || []).map((d, i) => [d, base[key]?.[i]]),
  );
  (extra?.dates || []).forEach((d, i) => {
    const v = extra[extraKey]?.[i];
    if (v != null) values.set(d, v);
  });
  const dates = [...values.keys()].sort();
  return { dates, [key]: dates.map((d) => values.get(d)) };
};

const scaleForecast = (forecast, factor) =>
  forecast && {
    ...forecast,
    predictions: Object.fromEntries(
      Object.entries(forecast.predictions).map(([h, p]) => [
        h,
        { ...p, values: p.values.map((v) => v * factor) },
      ]),
    ),
  };

// One ground-truth series as a percent, under a new key
const percentGroundTruth = (groundTruth, target, key) => ({
  dates: groundTruth?.dates || [],
  [key]: (groundTruth?.[target] || []).map((v) => (v == null ? v : v * 100)),
});

// The last observation before the reference date: what forecasters had
// (the reference week itself is not reported yet when they submit)
const latestObserved = (groundTruth, target, date) => {
  const dates = groundTruth?.dates || [];
  for (let i = dates.length - 1; i >= 0; i -= 1) {
    const v = groundTruth[target]?.[i];
    if (dates[i] < date && v != null) return { date: dates[i], value: v };
  }
  return null;
};

// Weeks from the latest reported week to a forecast week
const weeksAhead = (reportedWeek, forecastWeek) => {
  const weeks = Math.round(
    (Date.parse(forecastWeek) - Date.parse(reportedWeek)) / (7 * 86400000),
  );
  return `${weeks} week${weeks === 1 ? "" : "s"} ahead`;
};

const quantile = (prediction, q) => {
  const i = (prediction?.quantiles || []).findIndex((x) => Number(x) === q);
  return i === -1 ? null : prediction.values[i];
};

// A box for a model: next week's median against the latest observed value,
// and the available prediction intervals
const forecastTile = (label, model, forecast, latest, unit) => {
  const p = forecast?.predictions?.["1"];
  const tile = { label: `${label} forecast`, color: colorOf(model) };
  if (!p) return { ...tile, detail: "No forecast" };
  const median = quantile(p, 0.5);
  const ranges = DEFAULT_INTERVAL_DEFINITIONS.flatMap(
    ({ label, lowerQuantile, upperQuantile }) => {
      const low = quantile(p, lowerQuantile);
      const high = quantile(p, upperQuantile);
      return Number.isFinite(low) && Number.isFinite(high)
        ? [`${label} ${unit.format(low)}–${unit.format(high)}`]
        : [];
    },
  );
  const diff = latest ? median - latest.value : null;
  return {
    ...tile,
    value: unit.format(median),
    delta: latest && {
      up: diff > 0,
      flat: Math.abs(diff) < unit.step,
      text:
        latest.value > 0
          ? `${Math.round(Math.abs(diff / latest.value) * 100)}%`
          : unit.format(Math.abs(diff)),
    },
    detail: [
      `Week ending ${formatDate(p.date)}${latest ? ` (${weeksAhead(latest.date, p.date)})` : ""}`,
      ...ranges,
    ].join(" · "),
  };
};

const rateChangeTile = (forecast, date) => {
  const label = "Rate change forecast";
  const p = forecast?.predictions?.["1"];
  if (!p) return { label, detail: "No forecast" };
  const best = p.probabilities.indexOf(Math.max(...p.probabilities));
  return {
    label,
    value: RATE_CHANGE_LABELS[p.categories[best]],
    detail: `Week ending ${formatDate(p.date)} (${weeksAhead(shift(date, -7), p.date)}). ${Math.round(p.probabilities[best] * 100)}% probability (FluSight ensemble)`,
  };
};

/**
 * One statewide chart: an observed series, the forecasts drawn on it (in
 * drawing order) and its boxes. `tiles` names the models that get one.
 * Only what has data is kept: `hasData` says whether to show the chart.
 */
const buildChart = ({
  groundTruth,
  target,
  unit,
  date,
  models,
  tiles,
  extraTiles = [],
  peaks = null,
  samples = null,
  extraTraces = [],
  ...rest
}) => {
  const latest = latestObserved(groundTruth, target, date);
  const present = Object.fromEntries(
    Object.entries(models).filter(([, forecast]) => forecast),
  );
  const hasData =
    (groundTruth?.[target] || []).some((v) => v != null) ||
    Object.keys(present).length > 0 ||
    Boolean(peaks) ||
    extraTraces.length > 0;
  return {
    ...rest,
    target,
    hasData,
    extraTraces,
    data: {
      ground_truth: groundTruth,
      forecasts: { [date]: { [target]: present } },
      ...(peaks && { peaks }),
      ...(samples && { sample_trajectories: samples }),
    },
    models: Object.keys(present),
    facts: describeSeries(groundTruth, target, date, unit.floor),
    tiles: [
      latest && {
        label: "Reported",
        value: unit.format(latest.value),
        detail: `Week ending ${formatDate(latest.date)}`,
      },
      ...tiles
        .filter(([model]) => present[model])
        .map(([model, label]) =>
          forecastTile(label, model, present[model], latest, unit),
        ),
      ...extraTiles,
    ].filter((tile) => tile?.value != null),
  };
};

const PEAK_NOTE = (who) =>
  ` The point${who.length > 1 ? "s" : ""} with error bars ${who.length > 1 ? "show" : "shows"} ${who.join(" and ")} forecast${who.length > 1 ? "s" : ""} of this season's peak: the median peak height (vertical position) in the median peak week (horizontal position). The bars show the uncertainty: vertical for how high the peak gets, horizontal for when it happens.`;

// Flu: FluSight at state level, and MetroCast on the chart of the target it
// forecasts (ED visits; hospital admissions in California), with the peak
// forecasts (FluSight's drawn as in the peak view), and MetroCast's districts
const fluSection = (data, date, stateCode, intervals) => {
  const fs = data.flusight?.forecasts?.[date] || {};
  const mcTarget = metrocastTarget(data.metrocast);
  const mcOn = { [FLU_ED]: "ed", [FLU_HOSP_MC]: "hosp" }[mcTarget];
  const mc = metrocastEnsembles(data.metrocast?.forecasts?.[date]?.[mcTarget]);
  // In drawing order: the wide season band underneath
  const mcModels = { [MC_SEASON]: mc[MC_SEASON], [MC_4WK]: mc[MC_4WK] };
  const mcTiles = [[MC_4WK, "MetroCast ensemble"]];
  const peak = data.flusight?.peaks?.[date];
  const peakTraces = buildPeakForecastTraces({
    peaks: data.flusight?.peaks,
    selectedModels: [FLUSIGHT],
    selectedDates: [date],
    showMedian: intervals?.median ?? true,
    show50: intervals?.ci50 ?? true,
    show80: intervals?.ci80 ?? true,
    show95: intervals?.ci95 ?? true,
    nameSuffix: " peak",
  });
  // With a peak forecast the admissions chart spans the season, like the
  // peak view, through the end of the peak's whiskers
  const peakEnd = peakTraces
    .flatMap((t) => t.x)
    .filter(Boolean)
    .sort()
    .at(-1);
  const [year, month] = date.split("-").map(Number);
  const both =
    " This target is forecast independently by FluSight and by MetroCast.";

  const edPeaks =
    mcOn === "ed" && metrocastSeasonPeaks(data.metrocast?.peaks, date, FLU_ED);
  const ed = buildChart({
    title: "Emergency department visits",
    subtitle: `Percent of emergency department visits due to influenza (NSSP), statewide.${mcOn === "ed" ? both : ""}${edPeaks ? PEAK_NOTE(["MetroCast's full-season"]) : ""}`,
    groundTruth:
      mcOn === "ed"
        ? data.metrocast.ground_truth
        : percentGroundTruth(
            data.flusight?.ground_truth,
            FLU_ED_FLUSIGHT,
            FLU_ED,
          ),
    target: FLU_ED,
    unit: PERCENT,
    date,
    models: {
      ...(mcOn === "ed" && mcModels),
      [FLUSIGHT]: scaleForecast(fs[FLU_ED_FLUSIGHT]?.[FLUSIGHT], 100),
    },
    peaks: edPeaks || null,
    samples:
      mcOn === "ed"
        ? metrocastSamples(data.metrocast?.sample_trajectories, date, FLU_ED)
        : null,
    sources: ["flusight", ...(mcOn === "ed" ? ["metrocast"] : [])],
    tiles: [[FLUSIGHT, "FluSight ensemble"], ...(mcOn === "ed" ? mcTiles : [])],
  });

  const hospPeaks =
    mcOn === "hosp" &&
    metrocastSeasonPeaks(data.metrocast?.peaks, date, FLU_HOSP_MC, FLU_HOSP);
  const hospPeakNote = [
    peakTraces.length > 0 && "the FluSight ensemble's",
    hospPeaks && "MetroCast's full-season",
  ].filter(Boolean);
  const hosp = buildChart({
    title: "Hospital admissions",
    subtitle: `Weekly confirmed influenza hospital admissions (NHSN), statewide.${mcOn === "hosp" ? both : ""}${hospPeakNote.length ? PEAK_NOTE(hospPeakNote) : ""}`,
    groundTruth:
      mcOn === "hosp"
        ? mergeGroundTruth(
            data.flusight?.ground_truth,
            FLU_HOSP,
            data.metrocast.ground_truth,
            FLU_HOSP_MC,
          )
        : data.flusight?.ground_truth,
    target: FLU_HOSP,
    unit: COUNT,
    date,
    models: {
      ...(mcOn === "hosp" && mcModels),
      [FLUSIGHT]: fs[FLU_HOSP]?.[FLUSIGHT],
    },
    peaks: hospPeaks || null,
    samples:
      mcOn === "hosp"
        ? metrocastSamples(
            data.metrocast?.sample_trajectories,
            date,
            FLU_HOSP_MC,
            FLU_HOSP,
          )
        : null,
    sources: ["flusight", ...(mcOn === "hosp" ? ["metrocast"] : [])],
    tiles: [
      [FLUSIGHT, "FluSight ensemble"],
      ...(mcOn === "hosp" ? mcTiles : []),
    ],
    extraTiles: [
      rateChangeTile(fs["wk flu hosp rate change"]?.[FLUSIGHT], date),
    ],
    extraTraces: peakTraces,
    bounds: peakEnd && {
      start: `${month >= 8 ? year : year - 1}-08-01`,
      end: shift(peakEnd, 14),
    },
  });

  // MetroCast's full-season peak, on whichever chart it is drawn
  const mcPeaks = edPeaks || hospPeaks;
  const mcChart = mcOn === "ed" ? ed : hosp;
  const mcPeakSentence =
    mcPeaks &&
    peakSentence(
      Object.values(mcPeaks[date])[0][MC_SEASON].predictions,
      Object.values(mcPeaks[date])[1][MC_SEASON].predictions,
      mcChart.facts?.peak,
      mcOn === "ed" ? PERCENT.format : COUNT.format,
      mcChart.facts?.latest?.date,
      mcOn === "ed"
        ? "The MetroCast full-season ensemble forecasts this season's share of ED visits due to flu to peak at"
        : "The MetroCast full-season ensemble forecasts this season's hospital admissions to peak at",
      mcOn === "ed" ? "" : " a week",
    );

  const subLocations = data.subLocations
    .map((l) => {
      const target = metrocastTarget(l.data) ?? FLU_ED;
      const ens = metrocastEnsembles(l.data.forecasts?.[date]?.[target]);
      const models = [MC_SEASON, MC_4WK].filter((m) => ens[m]);
      return {
        key: l.abbreviation,
        title: l.location_name.replace(`, ${stateCode}`, ""),
        target,
        models,
        hasData:
          models.length > 0 ||
          (l.data.ground_truth?.[target] || []).some((v) => v != null),
        data: {
          ground_truth: l.data.ground_truth,
          forecasts: { [date]: { [target]: ens } },
          peaks: metrocastSeasonPeaks(l.data.peaks, date, target),
          sample_trajectories: metrocastSamples(
            l.data.sample_trajectories,
            date,
            target,
          ),
        },
      };
    })
    .filter((l) => l.hasData);
  const subsHosp = subLocations[0]?.target === FLU_HOSP_MC;
  const subMeasure = subsHosp
    ? "Weekly influenza hospital admissions"
    : "Percent of emergency department visits due to influenza";
  const subsNote = subsHosp
    ? " The map and ranking compare admissions per 100,000 people."
    : "";

  return {
    key: "flu",
    label: "Flu",
    source: "flusight",
    sources: [
      "flusight",
      ...(data.metrocast || subLocations.length ? ["metrocast"] : []),
    ],
    brief: [
      seriesSentence("Reported flu ED visits were", ed.facts, PERCENT.format),
      mcOn === "ed" && mcPeakSentence,
      seriesSentence(
        "Reported weekly flu hospital admissions were",
        hosp.facts,
        COUNT.format,
      ),
      peakSentence(
        peak?.["peak inc flu hosp"]?.[FLUSIGHT]?.predictions,
        peak?.["peak week inc flu hosp"]?.[FLUSIGHT]?.predictions,
        hosp.facts?.peak,
        COUNT.format,
        hosp.facts?.latest?.date,
      ),
      mcOn === "hosp" && mcPeakSentence,
    ],
    charts: [ed, hosp].filter((c) => c.hasData),
    subLocations,
    subsSubtitle: subLocations.some((l) => l.models.length)
      ? `${subMeasure} in each health district, with MetroCast's 4-week and full-season ensemble forecasts, and the full-season ensemble's forecast of the peak.${subsNote}`
      : `${subMeasure} in each health district. MetroCast has no district forecasts for this date, so only observed data is shown.${subsNote}`,
  };
};

// COVID-19 or RSV; nothing without the hub's file
const hubSection = (hub, hubData, date) => {
  if (!hubData) return null;
  const fc = hubData.forecasts?.[date] || {};
  const gt = hubData.ground_truth;
  const tiles = [[hub.ensemble, `${hub.hubName} ensemble`]];
  const ed = buildChart({
    title: "Emergency department visits",
    subtitle: `Percent of emergency department visits due to ${hub.label} (NSSP), statewide.`,
    groundTruth: percentGroundTruth(gt, hub.edTarget, hub.edKey),
    target: hub.edKey,
    unit: PERCENT,
    date,
    models: {
      [hub.ensemble]: scaleForecast(fc[hub.edTarget]?.[hub.ensemble], 100),
    },
    sources: [hub.key],
    tiles,
  });
  const hosp = buildChart({
    title: "Hospital admissions",
    subtitle: `Weekly confirmed ${hub.label} hospital admissions (NHSN), statewide.`,
    groundTruth: gt,
    target: hub.hospTarget,
    unit: COUNT,
    date,
    models: { [hub.ensemble]: fc[hub.hospTarget]?.[hub.ensemble] },
    sources: [hub.key],
    tiles,
  });
  return {
    ...hub,
    brief: [
      seriesSentence(
        `Reported ${hub.label} ED visits were`,
        ed.facts,
        PERCENT.format,
      ),
      seriesSentence(
        `Reported weekly ${hub.label} hospital admissions were`,
        hosp.facts,
        COUNT.format,
      ),
    ],
    charts: [ed, hosp].filter((c) => c.hasData),
    source: hub.key,
    sources: [hub.key],
  };
};

const StatTile = ({ label, value, detail, color, delta }) => (
  <Paper withBorder radius="md" p="sm">
    <Text size="xs" c="dimmed" tt="uppercase" fw={600}>
      {label}
    </Text>
    <Group gap="xs" align="baseline">
      <Text size="xl" fw={700} c={color}>
        {value ?? "—"}
      </Text>
      {delta && (
        <Text
          size="sm"
          fw={600}
          c={delta.flat ? "dimmed" : delta.up ? "red.7" : "teal.7"}
        >
          {delta.flat ? "≈ no change" : `${delta.up ? "▲" : "▼"} ${delta.text}`}{" "}
          <Text span size="xs" c="dimmed" fw={400}>
            vs. reported
          </Text>
        </Text>
      )}
    </Group>
    {detail && (
      <Text size="xs" c="dimmed">
        {detail}
      </Text>
    )}
  </Paper>
);

// "From FluSight, last fetched: ..." as under the forecast pages' charts:
// each source's name opens its About window; with several, each says when
// it was fetched
const SourceCaption = ({ sources, updated }) => (
  <Text size="xs" c="dimmed" lh={1.5}>
    From{" "}
    {sources.map((key, i) => {
      const about = getChartAbout(SOURCES[key].about);
      const when = updated?.[key] && <LastFetched timestamp={updated[key]} />;
      return (
        <Fragment key={key}>
          {i > 0 && (i === sources.length - 1 ? " and " : ", ")}
          <AboutHubOverlay
            title={about.title}
            renderTrigger={(open) => (
              <Anchor component="button" size="xs" onClick={open}>
                {about.sourceLabel}
              </Anchor>
            )}
          >
            {about.content}
          </AboutHubOverlay>
          {when && (sources.length > 1 ? <> ({when})</> : <>, {when}</>)}
        </Fragment>
      );
    })}
  </Text>
);

// One target or comparison in a disease tab, collapsible (see DiseasePanel),
// with where its data comes from at the bottom
const sectionId = (title) =>
  `summary-${title.toLowerCase().replace(/[^a-z0-9]+/g, "-")}`;

const Section = ({ title, subtitle, sources, updated, children }) => (
  <Accordion.Item
    value={title}
    id={sectionId(title)}
    // Clear of the mobile header when jumped to
    style={{ scrollMarginTop: 72 }}
  >
    <Accordion.Control>
      <Title order={3}>{title}</Title>
    </Accordion.Control>
    <Accordion.Panel>
      <Stack gap="xs">
        {subtitle && (
          <Text size="sm" c="dimmed">
            {subtitle}
          </Text>
        )}
        {children}
        {sources?.length > 0 && (
          <SourceCaption sources={sources} updated={updated} />
        )}
      </Stack>
    </Accordion.Panel>
  </Accordion.Item>
);

// Where every chart's window ends, as on the MetroCast page: a week past
// MetroCast's last full-season forecast week for the date. Without
// MetroCast, the same week of the season's end year.
const seasonWindowEnd = (files, date) => {
  let last = null;
  files.forEach((file) =>
    Object.values(file?.forecasts?.[date] || {}).forEach((models) =>
      Object.values(models || {}).forEach((model) =>
        Object.values(model?.predictions || {}).forEach((p) => {
          if (p?.date && (!last || p.date > last)) last = p.date;
        }),
      ),
    ),
  );
  if (last) return shift(last, 7);
  const [year, month] = date.split("-").map(Number);
  return `${month >= 8 ? year + 1 : year}-06-19`;
};

// A chart with its own zoom, back to the default window on a new date: a
// few months before the date to the end of the season (or `bounds`, if
// later)
const SummaryPlot = ({ bounds, seasonEnd, ...props }) => {
  const date = props.selectedDates[0];
  const firstDate = props.locationData.ground_truth?.dates?.[0];
  const [range, setRange] = useState(null);
  useEffect(() => setRange(null), [date]);
  const getDefaultRange = useCallback(
    (forRangeslider = false) => {
      const after = seasonEnd ?? shift(date, 7 * WEEKS_AFTER);
      const end = bounds?.end > after ? bounds.end : after;
      if (forRangeslider) return [firstDate ?? shift(date, -365), end];
      return [bounds?.start ?? shift(date, -7 * WEEKS_BEFORE), end];
    },
    [date, firstDate, bounds?.start, bounds?.end, seasonEnd],
  );
  return (
    <MetroPlotCard
      {...props}
      legendForExport
      // Only where MetroCast drew some: the others would say they have none
      showSampleTrajectories={
        props.showSampleTrajectories &&
        Boolean(props.locationData.sample_trajectories)
      }
      getDefaultRange={getDefaultRange}
      xAxisRange={range}
      setXAxisRange={setRange}
    />
  );
};

// Beside a chart with MetroCast's forecasts: the full-season ensemble's
// weekly quantiles beside its peak (or the peak alone), and the ensembles'
// sample trajectories. Each one setting for the whole page.
const MetroCastSwitches = ({
  quantiles,
  setQuantiles,
  samples,
  setSamples,
  hasPeaks,
  hasSamples,
}) => (
  <Group justify="flex-end" gap="lg">
    {hasSamples && (
      <Tooltip
        label="Some of the possible weekly paths the MetroCast ensembles simulated, one thin line each"
        openDelay={300}
      >
        <Switch
          size="xs"
          label="Sample trajectories"
          checked={samples}
          onChange={(e) => setSamples(e.currentTarget.checked)}
        />
      </Tooltip>
    )}
    {hasPeaks && (
      <Tooltip
        label="MetroCast's full-season ensemble: its weekly quantiles beside its peak forecast, or the peak alone"
        openDelay={300}
      >
        <Switch
          size="xs"
          label="Full-season quantiles"
          checked={quantiles}
          onChange={(e) => setQuantiles(e.currentTarget.checked)}
        />
      </Tooltip>
    )}
  </Group>
);

// `compare`: the all-locations snapshot for this disease and date, with the
// map shapes, for the comparisons with other states and between districts
const DiseasePanel = ({
  section,
  stateCode,
  chartProps,
  compare,
  setShowSeasonQuantiles,
  setShowSamples,
  updated,
}) => {
  // The switches, for the charts that have something for them
  const switches = (datasets) => {
    const hasPeaks = datasets.some((d) => d.peaks);
    const hasSamples = datasets.some((d) => d.sample_trajectories);
    return (
      (hasPeaks || hasSamples) && (
        <MetroCastSwitches
          quantiles={chartProps.showLongTermQuantiles}
          setQuantiles={setShowSeasonQuantiles}
          samples={chartProps.showSampleTrajectories}
          setSamples={setShowSamples}
          hasPeaks={hasPeaks}
          hasSamples={hasSamples}
        />
      )
    );
  };
  const sentences = section.brief.filter(Boolean);
  const subs = section.subLocations;
  const forecastDate = chartProps.selectedDates[0];
  const filename = `summary ${stateCode} ${section.key} ${forecastDate}`;
  const districtGrid = useRef(null);
  const [pdfStatus, setPdfStatus] = useState("idle");
  const handleDistrictDownload = async () => {
    if (!districtGrid.current) return;
    setPdfStatus("loading");
    try {
      await downloadDistrictForecastsPdf(districtGrid.current.children, subs, {
        stateName: SUMMARY_STATES[stateCode].name,
        date: forecastDate,
        filename: `${filename} metrocast district forecasts`,
        colorScheme: chartProps.colorScheme,
      });
      setPdfStatus("idle");
    } catch {
      setPdfStatus("error");
    }
  };
  const compareTitle = "National comparison";
  const briefTitle = "Comparison with last season";
  const subsTitle = `Local forecasts in ${subs?.length} health district${subs?.length === 1 ? "" : "s"}`;
  // Every section starts open: other states first, then the charts, then
  // last season
  // Only with a row for the state: Puerto Rico has no ED visits
  const hasCompare = ["ed", "hosp"].some(
    (m) => compare?.day?.[m]?.[compare.stateCode],
  );
  // The contents, in page order, with short labels; the districts stand
  // out, being easy to miss at the bottom
  const contents = [
    hasCompare && { title: compareTitle, label: compareTitle },
    ...section.charts.map((chart) => ({
      title: chart.title,
      label: CHART_SHORT_TITLES[chart.title] ?? chart.title,
    })),
    subs?.length > 0 && {
      title: subsTitle,
      label: subsTitle,
      highlight: true,
    },
    sentences.length > 0 && { title: briefTitle, label: briefTitle },
  ].filter(Boolean);
  const [open, setOpen] = useState(() => contents.map((c) => c.title));
  // Open the section if it was collapsed, then scroll to it
  const jumpTo = (title) => {
    setOpen((current) =>
      current.includes(title) ? current : [...current, title],
    );
    requestAnimationFrame(() =>
      document
        .getElementById(sectionId(title))
        ?.scrollIntoView({ behavior: "smooth", block: "start" }),
    );
  };
  return (
    <>
      {contents.length > 1 && (
        <Group
          gap={6}
          mb="sm"
          aria-label="Sections on this tab"
          style={{ rowGap: 2 }}
        >
          <Text size="xs" c="dimmed">
            Jump to:
          </Text>
          {contents.map((c, i) => (
            <Fragment key={c.title}>
              {i > 0 && (
                <Text size="xs" c="dimmed" aria-hidden>
                  ·
                </Text>
              )}
              <Anchor
                component="button"
                size="xs"
                fw={c.highlight ? 600 : 400}
                c={c.highlight ? undefined : "dimmed"}
                onClick={() => jumpTo(c.title)}
              >
                {c.highlight && (
                  <IconMapPin
                    size={12}
                    style={{ verticalAlign: "-1px", marginRight: 2 }}
                  />
                )}
                {c.label}
              </Anchor>
            </Fragment>
          ))}
        </Group>
      )}
      <Accordion
        multiple
        value={open}
        onChange={setOpen}
        variant="separated"
        chevronPosition="left"
      >
        {hasCompare && (
          <Section
            title={compareTitle}
            subtitle={
              <>
                {compare.stateName} (<Dot color={FOCUS_COLOR} />) among all
                states (<Dot color={PEER_COLOR} />) and the United States as a
                whole (<Dot color={REFERENCE_COLOR} />
                ): the latest reported week, and the hub ensemble&apos;s
                forecast for each of the 2 to 4 weeks after it.
              </>
            }
            sources={[section.source]}
            updated={updated}
          >
            <StateComparison
              {...compare}
              geo={compare.geo.states}
              filename={filename}
            />
          </Section>
        )}
        {section.charts.map((chart) => (
          <Section
            key={chart.title}
            title={chart.title}
            subtitle={chart.subtitle}
            sources={chart.sources}
            updated={updated}
          >
            {chart.tiles.length > 0 && (
              <SimpleGrid
                cols={{ base: 1, xs: chart.tiles.length }}
                spacing="sm"
              >
                {chart.tiles.map((tile) => (
                  <StatTile key={tile.label} {...tile} />
                ))}
              </SimpleGrid>
            )}
            {switches([chart.data])}
            <SummaryPlotDownload
              label={chart.title}
              filename={`${filename} ${chart.title}`}
            >
              <SummaryPlot
                {...chartProps}
                locationData={chart.data}
                selectedTarget={chart.target}
                selectedModels={chart.models}
                extraTraces={chart.extraTraces}
                bounds={chart.bounds}
              />
            </SummaryPlotDownload>
          </Section>
        ))}
        {subs?.length > 0 && (
          <Section
            title={subsTitle}
            subtitle={section.subsSubtitle}
            sources={["metrocast"]}
            updated={updated}
          >
            {compare?.day && (
              <DistrictComparison
                {...compare}
                geo={compare.geo.counties}
                filename={filename}
              />
            )}
            <Group justify="space-between" gap="xs">
              {switches(subs.map((l) => l.data))}
              <Button
                size="xs"
                variant="light"
                leftSection={<IconDownload size={16} />}
                loading={pdfStatus === "loading"}
                onClick={handleDistrictDownload}
              >
                Download district forecasts as PDF
              </Button>
            </Group>
            {pdfStatus === "error" && (
              <Text size="xs" c="red" role="alert">
                Could not download the district forecasts. Try again.
              </Text>
            )}
            {/* At most 3 per row, taller than the MetroCast page's tiles */}
            <SimpleGrid
              ref={districtGrid}
              cols={{ base: 1, xs: 2, md: 3 }}
              spacing="md"
            >
              {subs.map((l) => (
                <Box key={l.key} style={{ minWidth: 0, position: "relative" }}>
                  <SummaryPlot
                    {...chartProps}
                    isSmall
                    tileHeight={220}
                    title={l.title}
                    locationData={l.data}
                    selectedTarget={l.target}
                    selectedModels={l.models}
                  />
                </Box>
              ))}
            </SimpleGrid>
          </Section>
        )}
        {sentences.length > 0 && (
          <Section
            title={briefTitle}
            sources={section.sources}
            updated={updated}
          >
            <Stack gap={6}>
              {sentences.map((s) => (
                <Text key={s} size="sm">
                  {s}
                </Text>
              ))}
            </Stack>
          </Section>
        )}
      </Accordion>
    </>
  );
};

const FEEDBACK_EMAIL = "jo.lemaitresamra@gmail.com";

const ExternalLink = ({ href, children }) => (
  <Anchor href={href} target="_blank" rel="noopener noreferrer" inherit>
    {children}
  </Anchor>
);

// At the end of the page: where it all comes from
const Credits = () => (
  <Text size="xs" c="dimmed" lh={1.6}>
    RespiLens provides this page as a visualization on top of an important
    collective effort: the{" "}
    <ExternalLink href="https://github.com/cdcepi/FluSight-forecast-hub">
      FluSight
    </ExternalLink>
    ,{" "}
    <ExternalLink href="https://reichlab.io/metrocast-dashboard/">
      Flu MetroCast
    </ExternalLink>
    ,{" "}
    <ExternalLink href="https://github.com/CDCgov/covid19-forecast-hub">
      COVID-19
    </ExternalLink>{" "}
    and{" "}
    <ExternalLink href="https://github.com/CDCgov/rsv-forecast-hub">
      RSV
    </ExternalLink>{" "}
    Forecast Hubs, the modeling teams who submit their forecasts to them every
    week, and the surveillance data from CDC&apos;s{" "}
    <ExternalLink href="https://data.cdc.gov/Public-Health-Surveillance/Weekly-Hospital-Respiratory-Data-HRD-Metrics-by-Ju/ua7e-t2fy/about_data">
      NHSN
    </ExternalLink>{" "}
    and{" "}
    <ExternalLink href="https://www.cdc.gov/nssp/index.html">NSSP</ExternalLink>
    .
  </Text>
);

const FEEDBACK_DISMISSED = "summary-feedback-dismissed";
const readDismissed = () => {
  try {
    return sessionStorage.getItem(FEEDBACK_DISMISSED) === "true";
  } catch {
    return false;
  }
};

// A request for feedback, in the bottom corner once the reader has scrolled
// a fair way down; closed, it stays closed for the browser session
const FeedbackToast = ({ stateName }) => {
  const [dismissed, setDismissed] = useState(readDismissed);
  const [scrolled, setScrolled] = useState(false);
  useEffect(() => {
    if (dismissed || scrolled) return undefined;
    const onScroll = () => {
      if (window.scrollY > Math.max(600, window.innerHeight * 0.8))
        setScrolled(true);
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
    return () => window.removeEventListener("scroll", onScroll);
  }, [dismissed, scrolled]);
  const dismiss = () => {
    try {
      sessionStorage.setItem(FEEDBACK_DISMISSED, "true");
    } catch {
      // Private windows: closed for this page only
    }
    setDismissed(true);
  };
  return (
    <Transition mounted={scrolled && !dismissed} transition="slide-up">
      {(styles) => (
        <Paper
          withBorder
          shadow="lg"
          radius="md"
          p="md"
          role="dialog"
          aria-label="Feedback on this summary"
          style={{
            ...styles,
            position: "fixed",
            right: 16,
            bottom: 16,
            width: "min(340px, calc(100vw - 32px))",
            zIndex: 300,
          }}
        >
          <Group justify="space-between" align="flex-start" wrap="nowrap">
            <Text fw={700} size="sm">
              Help us improve this summary
            </Text>
            <CloseButton
              size="sm"
              onClick={dismiss}
              aria-label="Close the feedback request"
            />
          </Group>
          <Text size="sm" mt={4}>
            This page is new. What is missing, or what would you change? Even a
            one-line reply helps.
          </Text>
          <Button
            component="a"
            href={`mailto:${FEEDBACK_EMAIL}?subject=${encodeURIComponent(
              `RespiLens state summary feedback (${stateName})`,
            )}`}
            variant="light"
            size="xs"
            mt="sm"
            leftSection={<IconMail size={14} />}
          >
            Send us your ideas
          </Button>
        </Paper>
      )}
    </Transition>
  );
};

// Which of the state's ensembles are in for a date: FluSight, MetroCast
// (where it covers the state), and the COVID-19 and RSV hubs (where they
// cover it). Each counts once whatever its targets.
const ensembleStatus = (data, date) => {
  const has = (file, models) =>
    Object.values(file?.forecasts?.[date] || {}).some((targets) =>
      models.some((m) => targets?.[m]),
    );
  return [
    data.flusight && {
      name: "FluSight ensemble",
      ok: has(data.flusight, [FLUSIGHT]),
    },
    data.metrocast && {
      name: "MetroCast ensemble",
      ok: has(data.metrocast, Object.values(METROCAST_ENSEMBLES).flat()),
    },
    ...OTHER_HUBS.map(
      (hub) =>
        data.hubs[hub.key] && {
          name: `${hub.label} Hub ensemble`,
          ok: has(data.hubs[hub.key], [hub.ensemble]),
        },
    ),
  ].filter(Boolean);
};

// Green when every ensemble is in, orange when some are missing, red when
// none are; hovering lists each one. A missing one on the latest date is
// most likely still to come.
const EnsembleStatus = ({ status, latest }) => {
  const done = status.filter((e) => e.ok).length;
  const color = done === status.length ? "green" : done > 0 ? "orange" : "red";
  return (
    <Tooltip
      multiline
      withArrow
      position="bottom-start"
      // Narrower than the screen on phones
      style={{ width: "min(330px, calc(100vw - 32px))" }}
      events={{ hover: true, focus: true, touch: true }}
      label={
        <Stack gap={6} py={2}>
          {status.map((e) => (
            <Group key={e.name} gap={6} wrap="nowrap" align="flex-start">
              {e.ok ? (
                <IconCircleCheck
                  size={16}
                  color="var(--mantine-color-green-4)"
                  style={{ flexShrink: 0, marginTop: 2 }}
                />
              ) : (
                <IconClock
                  size={16}
                  color="var(--mantine-color-orange-4)"
                  style={{ flexShrink: 0, marginTop: 2 }}
                />
              )}
              <Text size="xs" inherit>
                {e.ok
                  ? `${e.name}: generated.`
                  : latest
                    ? `${e.name}: not generated yet. RespiLens will update automatically once it is.`
                    : `${e.name}: not generated for this date.`}
              </Text>
            </Group>
          ))}
          <Text size="xs" inherit opacity={0.75}>
            In general, all ensembles are published by 1 PM ET on Thursday.
          </Text>
        </Stack>
      }
    >
      <Badge
        variant="light"
        color={color}
        tabIndex={0}
        style={{ cursor: "help" }}
        leftSection={
          <Box
            w={8}
            h={8}
            style={{
              borderRadius: "50%",
              background: `var(--mantine-color-${color}-6)`,
            }}
          />
        }
      >
        {`Ensembles generated: ${done} of ${status.length}`}
      </Badge>
    </Tooltip>
  );
};

const StateSummaryPage = () => {
  const { location, date } = useParams();
  const navigate = useNavigate();
  const { colorScheme } = useMantineColorScheme();
  const {
    chartScale,
    setChartScale,
    intervalVisibility,
    setIntervalVisibility,
    showLegend,
    setShowLegend,
  } = useView();
  // Past seasons are drawn behind this one by default on this page; the
  // setting stays local so the forecast pages keep their own
  const [showOtherSeasons, setShowOtherSeasons] = useState(true);
  const [tab, setTab] = useState("flu");
  // MetroCast's full-season ensemble: its weekly quantiles beside its peak
  // forecast, unless hidden to see the peak alone
  const [showSeasonQuantiles, setShowSeasonQuantiles] = useState(true);
  // Their sample trajectories, on request
  const [showSamples, setShowSamples] = useState(false);
  const stateCode = location?.toUpperCase();
  const config = SUMMARY_STATES[stateCode];

  const { data, loading, error } = useAsyncData(
    config
      ? async () => {
          // A file that fails to load leaves its section empty, not the page
          const load = (path) =>
            fetchJson(getDataPath(path)).catch((e) => {
              console.error(e);
              return null;
            });
          const [flusight, meta, covid, rsv, snapshot, ...sourceMeta] =
            await Promise.all(
              [
                config.flusight,
                SOURCES.metrocast.meta,
                config.covid,
                config.rsv,
                "summary/snapshot.json",
                SOURCES.flusight.meta,
                SOURCES.covid.meta,
                SOURCES.rsv.meta,
              ].map(load),
            );
          // When each source was last fetched, for the captions
          const updated = Object.fromEntries(
            [
              ["metrocast", meta],
              ...["flusight", "covid", "rsv"].map((k, i) => [k, sourceMeta[i]]),
            ].map(([k, m]) => [k, m?.last_updated]),
          );
          // MetroCast's statewide location, if it covers this state
          const mcState = (meta?.locations || []).find(
            (l) => l.location_name === config.name,
          );
          const metrocast = mcState
            ? await load(
                `flumetrocast/${mcState.abbreviation}_flu_metrocast.json`,
              )
            : null;
          // Each map on its own: Puerto Rico has no county shapes
          const [states, counties] = await Promise.all([
            fetchNsspStatesGeoJson().catch(() => null),
            fetchNsspCountiesGeoJson(stateCode).catch(() => null),
          ]);
          const subLocations = (meta?.locations || [])
            .filter((l) => l.location_name.endsWith(`, ${stateCode}`))
            .sort((a, b) => (b.population || 0) - (a.population || 0));
          const subData = await Promise.all(
            subLocations.map((l) =>
              load(`flumetrocast/${l.abbreviation}_flu_metrocast.json`),
            ),
          );
          return {
            flusight,
            metrocast,
            hubs: { covid, rsv },
            snapshot,
            updated,
            geo: { states, counties },
            subLocations: subLocations
              .map((l, i) => ({ ...l, data: subData[i] }))
              .filter((l) => l.data),
          };
        }
      : null,
    [stateCode],
  );

  // Every date one of the shown ensembles has a forecast for: a date where
  // only individual models have submitted would show empty boxes
  const availableDates = useMemo(() => {
    if (!data) return [];
    const files = [
      data.flusight,
      data.metrocast,
      ...Object.values(data.hubs),
      ...data.subLocations.map((l) => l.data),
    ];
    const hasEnsemble = (targets) =>
      Object.values(targets || {}).some((models) =>
        ENSEMBLES.some((name) => models?.[name]),
      );
    const dates = files.flatMap((d) =>
      Object.entries(d?.forecasts || {})
        .filter(([, targets]) => hasEnsemble(targets))
        .map(([date]) => date),
    );
    return [...new Set(dates)].sort();
  }, [data]);

  const latestDate = availableDates.at(-1);
  const selectedDate = availableDates.includes(date) ? date : null;
  const index = availableDates.indexOf(selectedDate);
  const dateUrl = (date) => `/summary/${stateCode}/${date}`;
  const goTo = (date) => date && navigate(dateUrl(date));
  const dateLink = (offset) =>
    index >= 0 && availableDates[index + offset]
      ? { component: Link, to: dateUrl(availableDates[index + offset]) }
      : { disabled: true };

  // No date, or one with no forecast: go to the latest one
  useEffect(() => {
    if (latestDate && !selectedDate)
      navigate(`/summary/${stateCode}/${latestDate}`, { replace: true });
  }, [latestDate, selectedDate, stateCode, navigate]);

  const sections = useMemo(
    () =>
      data && selectedDate
        ? [
            fluSection(data, selectedDate, stateCode, intervalVisibility),
            ...OTHER_HUBS.map((hub) =>
              hubSection(hub, data.hubs[hub.key], selectedDate),
            ),
            // A disease with nothing to show gets no tab
          ].filter((section) => section?.charts.length > 0)
        : null,
    [data, selectedDate, stateCode, intervalVisibility],
  );

  const status = useMemo(
    () => (data && selectedDate ? ensembleStatus(data, selectedDate) : null),
    [data, selectedDate],
  );

  // Every chart on the page ends with the season, as on the MetroCast page
  const seasonEnd = useMemo(
    () =>
      data && selectedDate
        ? seasonWindowEnd(
            [data.metrocast, ...data.subLocations.map((l) => l.data)],
            selectedDate,
          )
        : null,
    [data, selectedDate],
  );

  if (!config) {
    return (
      <NotFoundPage
        title="No summary for this location"
        detail="State summaries are available for every state, DC and Puerto Rico: use the state's two-letter code, as in /summary/UT."
      />
    );
  }

  // Settings every chart on the page shares (the toolbox's)
  const chartProps = {
    colorScheme,
    selectedDates: selectedDate ? [selectedDate] : [],
    chartScale,
    intervalVisibility,
    showLegend,
    showOtherGroundTruthSeasons: showOtherSeasons,
    // The 4-week and full-season forecasts are drawn together
    span: "season",
    showLongTermQuantiles: showSeasonQuantiles,
    showSampleTrajectories: showSamples,
    groundTruthLabel: "Reported",
    seasonEnd,
    modelColorFn: colorOf,
  };
  const title = `${config.name} State Summary`;

  return (
    <>
      <Seo
        title={`RespiLens | ${title}`}
        description={`Flu, COVID-19 and RSV forecast summary for ${config.name}: ED visits, hospital admissions, peak and sub-state forecasts.`}
        canonicalPath={`/summary/${stateCode}`}
      />
      <Container size="lg" pt="md" pb="xl">
        <Stack gap="xl">
          <Group justify="space-between" align="flex-end" wrap="wrap">
            <div>
              <Anchor
                component={Link}
                to="/summary"
                size="sm"
                mb={4}
                style={{ display: "inline-flex", alignItems: "center", gap: 6 }}
              >
                <IconArrowLeft size={16} aria-hidden="true" />
                Back to US map
              </Anchor>
              <Group gap="xs">
                <Title order={1}>{title}</Title>
                <Badge variant="filled" color="red">
                  Beta
                </Badge>
                {status?.length > 0 && (
                  <EnsembleStatus
                    status={status}
                    latest={selectedDate === latestDate}
                  />
                )}
              </Group>
              <Text c="dimmed">
                Ensemble forecasts from FluSight
                {data && !data.metrocast ? "" : ", MetroCast"} and the COVID-19
                and RSV Forecast Hubs
              </Text>
            </div>
            <Group gap={4} wrap="nowrap">
              <Select
                aria-label="State"
                w={190}
                mr="xs"
                searchable
                allowDeselect={false}
                value={stateCode}
                onChange={(code) =>
                  code &&
                  navigate(
                    `/summary/${code}${selectedDate ? `/${selectedDate}` : ""}`,
                  )
                }
                data={STATE_OPTIONS}
              />
              <ActionIcon
                variant="default"
                size="lg"
                aria-label="Previous forecast date"
                {...dateLink(-1)}
              >
                <IconChevronLeft size={18} />
              </ActionIcon>
              <Select
                aria-label="Forecast date"
                w={150}
                searchable
                allowDeselect={false}
                value={selectedDate}
                onChange={goTo}
                data={[...availableDates].reverse()}
              />
              <ActionIcon
                variant="default"
                size="lg"
                aria-label="Next forecast date"
                {...dateLink(1)}
              >
                <IconChevronRight size={18} />
              </ActionIcon>
              <Popover position="bottom-end" shadow="md" width={360}>
                <Popover.Target>
                  <Tooltip label="Display options" openDelay={300}>
                    <ActionIcon
                      variant="subtle"
                      color="gray"
                      size="lg"
                      aria-label="Display options"
                    >
                      <IconAdjustmentsHorizontal size={18} />
                    </ActionIcon>
                  </Tooltip>
                </Popover.Target>
                <Popover.Dropdown>
                  <ForecastChartControls
                    chartScale={chartScale}
                    setChartScale={setChartScale}
                    intervalVisibility={intervalVisibility}
                    setIntervalVisibility={setIntervalVisibility}
                    showLegend={showLegend}
                    setShowLegend={setShowLegend}
                    showOtherGroundTruthSeasons={showOtherSeasons}
                    setShowOtherGroundTruthSeasons={setShowOtherSeasons}
                  />
                </Popover.Dropdown>
              </Popover>
            </Group>
          </Group>

          <Alert
            variant="light"
            color="yellow"
            icon={<IconAlertTriangle size={18} />}
            py="xs"
            styles={{
              root: {
                background: "var(--mantine-color-yellow-light)",
                borderColor: "var(--mantine-color-yellow-outline)",
              },
              message: {
                color: "var(--mantine-color-yellow-light-color)",
                fontWeight: 500,
              },
            }}
          >
            {FORECAST_NOTE}
          </Alert>

          {error && <Text c="red">Could not load the data: {error}</Text>}
          {!sections && !error && (
            <Center h={300}>{loading && <Loader />}</Center>
          )}

          {sections && (
            // One tab per disease. Only the open tab is mounted, so its
            // charts size themselves to the visible panel.
            <Tabs
              value={
                sections.some((s) => s.key === tab) ? tab : sections[0]?.key
              }
              onChange={setTab}
              keepMounted={false}
            >
              <Tabs.List mb="md">
                {sections.map((section) => (
                  <Tabs.Tab
                    key={section.key}
                    value={section.key}
                    fz="lg"
                    fw={600}
                  >
                    {section.label}
                  </Tabs.Tab>
                ))}
              </Tabs.List>
              {sections.map((section) => (
                <Tabs.Panel key={section.key} value={section.key}>
                  <DiseasePanel
                    section={section}
                    stateCode={stateCode}
                    chartProps={chartProps}
                    setShowSeasonQuantiles={setShowSeasonQuantiles}
                    setShowSamples={setShowSamples}
                    updated={data.updated}
                    compare={
                      data.snapshot && {
                        day: data.snapshot.dates[selectedDate]?.[section.key],
                        snapshot: data.snapshot,
                        geo: data.geo,
                        stateCode,
                        stateName: config.name,
                        date: selectedDate,
                      }
                    }
                  />
                </Tabs.Panel>
              ))}
            </Tabs>
          )}

          {sections && <Credits />}
          {sections && <FeedbackToast stateName={config.name} />}
        </Stack>
      </Container>
    </>
  );
};

export default StateSummaryPage;
