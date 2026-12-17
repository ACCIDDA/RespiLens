import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useLocation } from "react-router-dom";
import {
  Alert,
  Anchor,
  Box,
  Button,
  Center,
  Checkbox,
  Group,
  Loader,
  ScrollArea,
  SegmentedControl,
  Select,
  Slider,
  Stack,
  Switch,
  Table,
  Text,
  Tooltip,
  UnstyledButton,
} from "@mantine/core";
import {
  IconChevronDown,
  IconChevronUp,
  IconDownload,
} from "@tabler/icons-react";
import ChartCaption from "../ChartCaption";
import { ScoreHeatmap, ScoresOverTime } from "../EvaluationCharts";
import GradientBar from "../GradientBar";
import ModelFilters from "../ModelFilters";
import ModelInfo, { ModelInfoNote } from "../ModelInfo";
import ModelSelector from "../ModelSelector";
import { useEvaluation } from "../../hooks/useEvaluation";
import { useEvaluationFile } from "../../hooks/useEvaluationFile";
import { useEvaluationTarget } from "../../hooks/useEvaluationTarget";
import { useModelListOptions } from "../../hooks/useModelListOptions";
import { useView } from "../../hooks/useView";
import { downloadChartPng } from "../../utils/downloadChartPng";
import {
  METROCAST_SUBLOCATION_TO_STATE_URL,
  buildForecastPath,
  isMetrocastRoot,
  setEvaluationInPathname,
} from "../../utils/forecastRoutes";
import { NSSP_STATE_NAME_TO_INFO } from "../../utils/nsspGeo";
import { isEnsembleEligible, isModelListed } from "../../utils/modelInfo";
import { getModelColor } from "../../config/datasets";
import {
  DEFAULT_MIN_SUBMITTED,
  METRICS,
  addWeeks,
  evaluateModels,
  getDistance,
  getGradient,
  getRankLabels,
  getTargetWeeks,
  selectForecasts,
} from "../../utils/evaluation";

// The last target weeks reported
const SPANS = ["2", "4", "8"];

const formatDate = (date) =>
  new Date(`${date}T00:00:00Z`).toLocaleDateString("en-US", {
    month: "short",
    day: "numeric",
    year: "numeric",
    timeZone: "UTC",
  });

// The parts of the WIS, in the order they are drawn
const WIS_PARTS = [
  { key: "under", label: "Underprediction", short: "Under", color: "#2a78d6" },
  { key: "spread", label: "Spread", short: "Spread", color: "#9aa1ab" },
  { key: "over", label: "Overprediction", short: "Over", color: "#eb7814" },
];

const Swatch = ({ color }) => (
  <Box
    component="span"
    mr={4}
    style={{
      display: "inline-block",
      width: 9,
      height: 9,
      borderRadius: 2,
      background: color,
    }}
  />
);

// One model's WIS split into its parts, as shares of the whole
const WisParts = ({ row }) => {
  const description = WIS_PARTS.map(
    ({ key, label }) =>
      `${label}: ${Math.round((100 * row[key]) / row.wis) || 0}% (${row[key].toPrecision(3)})`,
  );
  return (
    <Tooltip
      label={description.map((line) => (
        <div key={line}>{line}</div>
      ))}
    >
      <div
        role="img"
        aria-label={description.join(", ")}
        style={{
          display: "flex",
          gap: 1,
          height: 12,
          minWidth: 140,
          overflow: "hidden",
          borderRadius: 2,
        }}
      >
        {/* Shares, as flex values that sum to less than 1 don't fill the bar */}
        {WIS_PARTS.map(({ key, color }) => (
          <div
            key={key}
            style={{
              flex: `${(100 * row[key]) / row.wis || 0} 0 0`,
              background: color,
            }}
          />
        ))}
      </div>
    </Tooltip>
  );
};

// `colorBy`: what orders a column's colors, lowest best. Scores are on a log
// scale, so that one very high score doesn't flatten the others
const COLUMNS = [
  {
    key: "logRelativeWis",
    label: "Rel. log WIS",
    help: "Pairwise relative WIS on log-transformed admissions, scaled so that the baseline is 1. Lower is better. This is the score CDC uses to rank models.",
    digits: 2,
    colorBy: (row) => Math.log(row.logRelativeWis),
    logOnly: true,
  },
  {
    key: "relativeWis",
    label: "Rel. WIS",
    help: "Pairwise relative WIS, scaled so that the baseline is 1. Lower is better.",
    digits: 2,
    colorBy: (row) => Math.log(row.relativeWis),
  },
  {
    key: "logWis",
    label: "Log WIS",
    help: "Mean WIS after a log(x + 1) transform of admissions, which gives small and large states similar weight. Lower is better.",
    digits: 3,
    colorBy: (row) => Math.log(row.logWis),
    logOnly: true,
  },
  {
    key: "wis",
    label: "WIS",
    help: "Mean weighted interval score. Lower is better. Models that submitted different forecasts are not directly comparable.",
    digits: 2,
    colorBy: (row) => Math.log(row.wis),
  },
  {
    key: "parts",
    label: "WIS breakdown",
    help: "Share of the WIS due to underprediction, interval width (spread) and overprediction.",
  },
  {
    key: "mae",
    label: "MAE",
    help: "Mean absolute error of the median forecast. Lower is better.",
    digits: 2,
    colorBy: (row) => Math.log(row.mae),
  },
  {
    key: "coverage50",
    label: "50% coverage",
    help: "Percent of reported values inside the 50% prediction interval. A calibrated model is at 50%.",
    colorBy: (row) => Math.abs(row.coverage50 - 50),
    digits: 0,
    suffix: "%",
  },
  {
    key: "coverage95",
    label: "95% coverage",
    help: "Percent of reported values inside the 95% prediction interval. A calibrated model is at 95%.",
    colorBy: (row) => Math.abs(row.coverage95 - 95),
    digits: 0,
    suffix: "%",
  },
  {
    key: "submittedPercent",
    label: "Submitted",
    help: "Percent of all forecasts (date, horizon and location) that this model submitted, including weeks not reported yet.",
    digits: 1,
    suffix: "%",
    highestFirst: true,
  },
];

const Reference = ({ doi, children }) => (
  <Anchor
    href={`https://doi.org/${doi}`}
    target="_blank"
    rel="noopener noreferrer"
    inherit
  >
    {children}
  </Anchor>
);

const Control = ({ label, children }) => (
  <Stack gap={4}>
    <Text size="xs" c="dimmed">
      {label}
    </Text>
    {children}
  </Stack>
);

// "3/57" as a small round badge, one number above the other
const RankBadge = ({ rank }) => {
  const [place, count] = rank.split("/");
  return (
    <Box
      component="span"
      ml={6}
      role="img"
      aria-label={`Rank ${place} of ${count}`}
      style={{
        display: "inline-flex",
        flexDirection: "column",
        alignItems: "center",
        justifyContent: "center",
        width: 26,
        height: 26,
        borderRadius: "50%",
        background: "var(--mantine-color-body)",
        color: "var(--mantine-color-text)",
        fontSize: 10,
        lineHeight: "10px",
        verticalAlign: "middle",
      }}
    >
      <span style={{ fontWeight: 700 }}>{place}</span>
      <span
        style={{
          borderTop: "1px solid var(--mantine-color-dimmed)",
          fontSize: 8,
          lineHeight: "9px",
          fontWeight: 400,
        }}
      >
        {count}
      </span>
    </Box>
  );
};

const ScoreTable = ({
  rows,
  columns,
  isRank,
  selectedModels,
  setSelectedModels,
  file,
  modelInfo,
  target,
}) => {
  const [picked, setSort] = useState(null);
  // By the first column, CDC's ranking score, until a header is clicked
  const isPicked = ["model", ...columns.map(({ key }) => key)].includes(
    picked?.key,
  );
  const sortKey = isPicked ? picked.key : columns[0].key;
  const descending = isPicked && picked.descending;
  const sorted = useMemo(() => {
    const direction = descending ? -1 : 1;
    // Models without a score always go last
    return [...rows].sort((a, b) => {
      const x = a[sortKey];
      const y = b[sortKey];
      if (Number.isNaN(x) || Number.isNaN(y))
        return Number.isNaN(x) - Number.isNaN(y);
      return (
        direction * (typeof x === "string" ? x.localeCompare(y) : x - y || 0)
      );
    });
  }, [rows, sortKey, descending]);

  const gradients = useMemo(
    () =>
      new Map(
        columns
          .filter(({ colorBy }) => colorBy)
          .map(({ key, colorBy }) => [key, getGradient(rows.map(colorBy))]),
      ),
    [rows, columns],
  );

  const ranks = useMemo(
    () =>
      new Map(
        columns
          .filter(({ colorBy }) => isRank && colorBy)
          .map(({ key, colorBy }) => {
            const list = getRankLabels(rows.map(colorBy));
            return [key, new Map(rows.map(({ model }, i) => [model, list[i]]))];
          }),
      ),
    [rows, columns, isRank],
  );

  const header = ({ key, label, help: text, highestFirst = false }) => {
    const help = text?.replaceAll("the baseline", file.baseline);
    if (key === "parts")
      return (
        <Table.Th key={key}>
          <Tooltip label={help} multiline w={260}>
            <div style={{ whiteSpace: "nowrap" }}>
              <Text fz="sm" fw={600}>
                {label}
              </Text>
              <Text size="xs" c="dimmed" fw={400}>
                {WIS_PARTS.map((part) => (
                  <Text span inherit key={part.key} mr={6}>
                    <Swatch color={part.color} />
                    {part.short}
                  </Text>
                ))}
              </Text>
            </div>
          </Tooltip>
        </Table.Th>
      );
    const isSorted = sortKey === key;
    const Icon = descending ? IconChevronDown : IconChevronUp;
    return (
      <Table.Th
        key={key}
        ta={key === "model" ? "left" : "right"}
        aria-sort={
          isSorted ? (descending ? "descending" : "ascending") : "none"
        }
      >
        <Tooltip label={help} disabled={!help} multiline w={260}>
          <UnstyledButton
            fz="sm"
            fw={600}
            style={{ whiteSpace: "nowrap" }}
            onClick={() =>
              setSort({
                key,
                descending: isSorted ? !descending : highestFirst,
              })
            }
          >
            {label}
            {isSorted && (
              <Icon
                size={14}
                style={{ marginLeft: 4, verticalAlign: "middle" }}
              />
            )}
          </UnstyledButton>
        </Tooltip>
      </Table.Th>
    );
  };

  return (
    <ScrollArea.Autosize mah="70vh" type="auto">
      <Table
        stickyHeader
        highlightOnHover
        fz="sm"
        verticalSpacing={6}
        horizontalSpacing={6}
      >
        <Table.Thead>
          <Table.Tr>
            {header({ key: "model", label: "Model" })}
            {columns.map(header)}
          </Table.Tr>
        </Table.Thead>
        <Table.Tbody>
          {sorted.map((row) => (
            <Table.Tr
              key={row.model}
              fw={
                [file.baseline, file.ensemble].includes(row.model)
                  ? 700
                  : undefined
              }
            >
              <Table.Td
                style={{
                  whiteSpace: "nowrap",
                  ...(selectedModels.includes(row.model) && {
                    background: "var(--mantine-color-blue-1)",
                    boxShadow: "inset 3px 0 var(--mantine-color-blue-6)",
                  }),
                }}
              >
                <label style={{ cursor: "pointer" }}>
                  <Checkbox
                    size="xs"
                    mr={8}
                    display="inline-block"
                    style={{ verticalAlign: "middle" }}
                    aria-label={`Select ${row.model}`}
                    checked={selectedModels.includes(row.model)}
                    onChange={(event) =>
                      setSelectedModels(
                        event.currentTarget.checked
                          ? [...selectedModels, row.model]
                          : selectedModels.filter(
                              (model) => model !== row.model,
                            ),
                      )
                    }
                  />
                  <Box
                    component="span"
                    mr={8}
                    style={{
                      display: "inline-block",
                      width: 9,
                      height: 9,
                      borderRadius: "50%",
                      background: getModelColor(row.model),
                    }}
                  />
                  <Text
                    span
                    inherit
                    mr={4}
                    {...(row.model !== file.baseline &&
                      !isEnsembleEligible(
                        row.model,
                        modelInfo?.[row.model],
                        target,
                      ) && {
                        c: "dimmed",
                        fs: "italic",
                      })}
                  >
                    {row.model}
                  </Text>
                </label>
                <span
                  style={{ display: "inline-flex", verticalAlign: "middle" }}
                >
                  <ModelInfo
                    model={row.model}
                    info={modelInfo?.[row.model]}
                    target={target}
                  />
                </span>
              </Table.Td>
              {columns.map(({ key, digits, suffix = "", colorBy }) =>
                key === "parts" ? (
                  <Table.Td key={key}>
                    <WisParts row={row} />
                  </Table.Td>
                ) : (
                  <Table.Td
                    key={key}
                    ta="right"
                    py={isRank ? 3 : undefined}
                    style={{
                      fontVariantNumeric: "tabular-nums",
                      whiteSpace: "nowrap",
                      background:
                        colorBy && gradients.get(key).color(colorBy(row)),
                    }}
                  >
                    {Number.isFinite(row[key])
                      ? `${row[key].toFixed(digits)}${suffix}`
                      : "–"}
                    {ranks.get(key)?.get(row.model) && (
                      <RankBadge rank={ranks.get(key).get(row.model)} />
                    )}
                  </Table.Td>
                ),
              )}
            </Table.Tr>
          ))}
        </Table.Tbody>
      </Table>
    </ScrollArea.Autosize>
  );
};

// The models' filters in file names
const FILTER_NAMES = {
  ensembles: "ensembles-only",
  single: "no-ensembles",
  noHub: "no-ensembles-of-hub-models",
  in: "in-hub-ensemble",
  out: "not-in-hub-ensemble",
};

// The date a forecast was made, or the week it is for
const DATE_GROUPINGS = [
  { value: "date", label: "Forecast date" },
  { value: "target", label: "Target end date" },
];

// Models without a score go last
const toSortable = (value) => (Number.isFinite(value) ? value : 1e12);

const toOptions = (values, label = (value) => value) =>
  values.map((value) => ({ value, label: label(value) }));

// Every model's scores for a season, over the dates, horizons and places
// picked: a table, the season over time, or a heatmap.
const EvaluationView = ({ location }) => {
  const { currentDataset, metadata, metrocastSpan, setSelectedModels } =
    useView();
  const { target: selectedTarget } = useEvaluationTarget();
  const { pathname } = useLocation();
  const {
    shown,
    show,
    getSetting: get,
    updateSettings: update,
    isEveryPlace,
    selectedModels: selectedList,
  } = useEvaluation();
  const selectedKey = selectedList.join(",");
  const selectedModels = useMemo(
    () => selectedKey.split(",").filter(Boolean),
    [selectedKey],
  );
  const isMetrocast = currentDataset.shortName === "metrocast";
  const folder = currentDataset.dataPath;

  const { file: index, error: indexError } = useEvaluationFile(
    folder,
    "evaluation",
  );
  const forecastSpan = isMetrocast ? metrocastSpan : "4wk";
  const files = index?.[selectedTarget]?.[forecastSpan] || {};
  const seasons = Object.keys(files);
  const season = seasons.includes(get("season")) ? get("season") : seasons[0];
  const { file, error: fileError } = useEvaluationFile(folder, files[season]);
  const error = indexError || fileError;

  const dates = file?.dates || [];
  const span = SPANS.includes(get("span")) ? get("span") : null;
  const pickDate = (key, fallback) =>
    dates.includes(get(key)) ? get(key) : fallback;
  const horizons = (file?.horizons || []).map(String);
  const horizon = horizons.includes(get("horizon")) ? get("horizon") : null;
  const targetWeeks = useMemo(() => (file ? getTargetWeeks(file) : []), [file]);
  const weeks = useMemo(
    () => (span ? targetWeeks.slice(-Number(span)) : null),
    [span, targetWeeks],
  );
  // With a span, the dates of every forecast of its weeks
  const spanDates =
    weeks &&
    dates.filter((date) =>
      (horizon ? [horizon] : horizons).some((ahead) =>
        weeks.includes(addWeeks(date, Number(ahead))),
      ),
    );
  const from = spanDates ? spanDates[0] : pickDate("from", dates[0]);
  const to = spanDates ? spanDates.at(-1) : pickDate("to", dates.at(-1));
  const isWholeSeason = !span && from === dates[0] && to === dates.at(-1);
  // The US page averages over the states, as CDC does, or scores the national
  // forecast; a state's page scores that state. MetroCast averages over every
  // place, or scores the page's
  const hasPlaces = location === "US" || isMetrocast;
  const place =
    isEveryPlace || (location === "US" && get("place") !== "one")
      ? null
      : location;
  const placeNames = useMemo(
    () =>
      new Map(
        (metadata?.locations || []).map((entry) => [
          entry.abbreviation,
          entry.location_name,
        ]),
      ),
    [metadata],
  );
  // MetroCast places with their state first: "CO", "CO · denver"
  const placeLabels = useMemo(
    () =>
      new Map(
        (isMetrocast ? file?.locations || [] : []).map((id) => {
          const name = placeNames.get(id);
          const state = NSSP_STATE_NAME_TO_INFO[name]?.abbreviation;
          const parent =
            METROCAST_SUBLOCATION_TO_STATE_URL[id] ||
            name?.match(/, ([A-Z]{2})$/)?.[1];
          return [id, state || (parent ? `${parent} · ${id}` : id)];
        }),
      ),
    [isMetrocast, file, placeNames],
  );
  // MetroCast's places are states and, within them, cities and counties
  const states = useMemo(
    () =>
      new Set(
        (file?.locations || []).filter(
          (id) => NSSP_STATE_NAME_TO_INFO[placeNames.get(id)],
        ),
      ),
    [file, placeNames],
  );
  const hasLevels =
    isEveryPlace && states.size > 0 && states.size < file.locations.length;
  const level =
    hasLevels && ["states", "local"].includes(get("level"))
      ? get("level")
      : null;
  const places = useMemo(
    () =>
      level &&
      new Set(
        file.locations.filter((id) => states.has(id) === (level === "states")),
      ),
    [level, file, states],
  );
  const minSubmitted = Math.min(
    100,
    Math.max(0, Number(get("min") ?? DEFAULT_MIN_SUBMITTED) || 0),
  );
  // The slider follows the pointer; the scores wait for its release
  const [sliderValue, setSliderValue] = useState(minSubmitted);
  useEffect(() => setSliderValue(minSubmitted), [minSubmitted]);

  // Targets without log scores only have the WIS
  const metrics = Object.keys(METRICS).filter(
    (key) =>
      file?.[METRICS[key].scores] &&
      (shown === "heatmap"
        ? METRICS[key].inHeatmap
        : !METRICS[key].heatmapOnly),
  );
  const metric = metrics.includes(get("metric")) ? get("metric") : metrics[0];
  // How much models submitted is shown over time for all of them
  const isSubmission = shown === "time" && METRICS[metric]?.isSubmission;
  const minScored = isSubmission ? 0 : minSubmitted;

  const selection = useMemo(
    () =>
      file &&
      selectForecasts(file, {
        from,
        to,
        weeks,
        horizon,
        location: place,
        places,
        minSubmitted: minScored,
      }),
    [file, from, to, weeks, horizon, place, places, minScored],
  );
  const rows = useMemo(
    () => (selection ? evaluateModels(selection) : []),
    [selection],
  );

  // The table and the heatmap list the models that pass the filters; over time,
  // the model selector has them
  const [listOptions] = useModelListOptions();
  const modelInfo = metadata?.model_info;
  const listedRows = useMemo(
    () =>
      shown === "time" || !modelInfo
        ? rows
        : rows.filter(({ model }) =>
            isModelListed(model, modelInfo[model], selectedTarget, listOptions),
          ),
    [rows, shown, modelInfo, selectedTarget, listOptions],
  );

  // Over time: each date's forecasts, or all those so far
  const soFar = { 1: "total", average: "average" }[get("cumulative")] || null;
  // The table's ranks and the ones over time are separate settings
  const rankSetting = shown === "time" ? "time_rank" : "rank";
  const isRank = get(rankSetting) === "1";
  const isOutlined = get("outline") !== "0";
  const groupings = [
    ...(place ? [] : [{ value: "place", label: "Place" }]),
    ...DATE_GROUPINGS,
    { value: "horizon", label: "Horizon" },
  ];
  const by = groupings.some(({ value }) => value === get("by"))
    ? get("by")
    : groupings[0].value;

  const timeBy = get("time_by") === "target" ? "target" : "date";

  // In the heatmap's cells, unless there are many columns: states or a long season
  const datesPicked = dates.filter((date) => date >= from && date <= to);
  const hasValues = get("values")
    ? get("values") === "1"
    : by === "horizon" || (by !== "place" && datesPicked.length <= 12);

  // Over time, the baseline is always there to compare with
  const plottedModels = useMemo(
    () =>
      file
        ? [...new Set([file.baseline, ...selectedModels])].filter((model) =>
            file.models.includes(model),
          )
        : [],
    [file, selectedModels],
  );
  const scoredModels = useMemo(
    () => new Set(rows.map(({ model }) => model)),
    [rows],
  );

  // The PNG's name says what was picked, as in
  // respilens-flu-hosp-evaluation-over-time-cumulative-wis-all-states-2026-10-10-to-2026-11-28-min75.png
  const chartRef = useRef(null);
  const isTotal = soFar === "total";
  const downloadName = [
    currentDataset.shortName,
    files[season]?.split("_")[2],
    forecastSpan === "season" && "full-season",
    "evaluation",
    shown === "heatmap" ? `heatmap-by-${by}` : "over-time",
    shown === "time" && timeBy === "target" && "by-target-date",
    shown === "time" &&
      { total: "cumulative", average: "season-average" }[soFar],
    shown === "time" && isRank && !isTotal && "rank",
    METRICS[metric]?.label,
    place ||
      { states: "states", local: "local-areas" }[level] ||
      (isMetrocast ? "all-places" : "all-states"),
    weeks && "weeks-ending",
    weeks ? weeks[0] : from,
    weeks ? `to-${weeks.at(-1)}` : from !== to && `to-${to}`,
    horizon && `horizon-${horizon}`,
    `min${minScored}`,
    shown === "heatmap" && FILTER_NAMES[listOptions.kind],
    shown === "heatmap" && FILTER_NAMES[listOptions.hub],
  ]
    .filter(Boolean)
    .join("-");

  if (error) {
    return (
      <Alert color="red" variant="light" title="Unable to load the scores">
        {error.message}
      </Alert>
    );
  }
  if (!index) {
    return (
      <Center h={300}>
        <Loader />
      </Center>
    );
  }

  if (!season) {
    return (
      <Text size="sm" c="dimmed">
        No scores for this target
        {forecastSpan === "season" &&
          " over the full season. Select 4 weeks instead"}
        .
      </Text>
    );
  }

  const toggle = (label, setting, isOn, off = null) => (
    <Switch
      size="xs"
      label={label}
      checked={isOn}
      onChange={() => update({ [setting]: isOn ? off : "1" })}
    />
  );

  const dateOptions = (isAllowed) =>
    dates
      .filter(isAllowed)
      .map((date) => ({ value: date, label: formatDate(date) }));

  return (
    <Stack gap="md">
      <Group gap="lg" align="flex-end">
        <Control label="Show">
          <SegmentedControl
            size="xs"
            data={[
              { value: "table", label: "Table" },
              { value: "time", label: "Over time" },
              { value: "heatmap", label: "Heatmap" },
            ]}
            value={shown}
            onChange={show}
            aria-label="Show"
          />
        </Control>
        <Control label="Season">
          <Select
            size="xs"
            w={120}
            data={seasons.map((value) => ({
              value,
              label: value.replace("-20", "–"),
            }))}
            value={season}
            onChange={(value) =>
              update({ season: value, from: null, to: null })
            }
            allowDeselect={false}
            aria-label="Season"
          />
        </Control>
        <Control label="Target weeks">
          <SegmentedControl
            size="xs"
            data={[
              ...SPANS.map((value) => ({ value, label: `Last ${value}` })),
              { value: "season", label: "Season" },
            ]}
            // Nothing is highlighted for other dates
            value={span || (isWholeSeason ? "season" : "")}
            onChange={(value) =>
              update({
                span: value === "season" ? null : value,
                from: null,
                to: null,
              })
            }
            aria-label="Target weeks"
          />
        </Control>
        <Control label="Forecast dates">
          <Group gap="xs">
            <Select
              size="xs"
              w={130}
              data={dateOptions((date) => date <= to)}
              value={from ?? null}
              onChange={(value) => update({ span: null, from: value, to })}
              allowDeselect={false}
              aria-label="First forecast date"
            />
            <Text size="xs" c="dimmed">
              to
            </Text>
            <Select
              size="xs"
              w={130}
              data={dateOptions((date) => date >= from)}
              value={to ?? null}
              onChange={(value) => update({ span: null, from, to: value })}
              allowDeselect={false}
              aria-label="Last forecast date"
            />
          </Group>
        </Control>
        <Control label="Horizon (weeks)">
          {horizons.length <= 4 ? (
            <SegmentedControl
              size="xs"
              data={[{ value: "all", label: "All" }, ...toOptions(horizons)]}
              value={horizon ?? "all"}
              onChange={(value) =>
                update({ horizon: value === "all" ? null : value })
              }
              aria-label="Horizon"
            />
          ) : (
            <Select
              size="xs"
              w={100}
              data={[{ value: "all", label: "All" }, ...toOptions(horizons)]}
              value={horizon ?? "all"}
              onChange={(value) =>
                update({ horizon: value === "all" ? null : value })
              }
              allowDeselect={false}
              aria-label="Horizon"
            />
          )}
        </Control>
        {/* No place to go back to when none was picked */}
        {hasPlaces && !(isEveryPlace && isMetrocastRoot(pathname)) && (
          <Control label="Places">
            <SegmentedControl
              size="xs"
              data={[
                {
                  value: "every",
                  label: isMetrocast ? "All places" : "All states",
                },
                {
                  value: "one",
                  label: isMetrocast
                    ? `${placeNames.get(location) || location} only`
                    : "National only",
                },
              ]}
              value={place ? "one" : "every"}
              onChange={(value) =>
                update({
                  place: value === "every" && !isMetrocast ? null : value,
                })
              }
              aria-label="Places"
            />
          </Control>
        )}
        {hasLevels && (
          <Control label="Average over">
            <SegmentedControl
              size="xs"
              data={[
                { value: "all", label: "All" },
                { value: "states", label: "States" },
                { value: "local", label: "Local areas" },
              ]}
              value={level || "all"}
              onChange={(value) =>
                update({ level: value === "all" ? null : value })
              }
              aria-label="Average over"
            />
          </Control>
        )}
        <Control label={`Minimum submitted: ${sliderValue}% of forecasts`}>
          <Slider
            w={280}
            h={26}
            size="sm"
            min={0}
            max={100}
            step={5}
            label={null}
            value={sliderValue}
            disabled={isSubmission}
            onChange={setSliderValue}
            onChangeEnd={(value) =>
              update({ min: value === DEFAULT_MIN_SUBMITTED ? null : value })
            }
            thumbLabel="Minimum % of forecasts submitted"
          />
        </Control>
        {shown !== "time" && modelInfo && (
          <Control label="Models">
            <Group gap="xs">
              <ModelFilters />
            </Group>
          </Control>
        )}
      </Group>

      <Text size="xs" c="dimmed" maw={820}>
        RespiLens displays standard metrics for probabilistic epidemic forecast
        evaluation. Read more:{" "}
        <Reference doi="10.1371/journal.pcbi.1008618">
          Bracher et al. (2021)
        </Reference>{" "}
        on the WIS,{" "}
        <Reference doi="10.1371/journal.pcbi.1011393">
          Bosse et al. (2023)
        </Reference>{" "}
        on log-scale evaluation, and{" "}
        <Reference doi="10.1073/pnas.2113561119">
          Cramer et al. (2022)
        </Reference>{" "}
        and{" "}
        <Reference doi="10.1038/s41467-024-50601-9">
          Mathis et al. (2024)
        </Reference>{" "}
        on forecast evaluation. As not all models forecast every date and
        location, the relative scores compare each pair of models on the
        forecasts they both submitted.{" "}
        {file &&
          `The baseline, which always scores 1, is ${file.baseline}${
            forecastSpan === "4wk"
              ? ""
              : " (the hub's own baseline does not forecast beyond 4 weeks)"
          }. `}
        The absolute scores use all the forecasts a model submitted.
        <b>
          {" "}
          {forecastSpan === "4wk"
            ? "RespiLens evaluation scores 4-week-ahead forecasts, on horizons 0 to 3."
            : "RespiLens evaluation scores full-season weekly forecasts at all horizons. Peak forecasts are not scored."}
        </b>{" "}
        Selected models are highlighted in the heatmap and plotted over time,
        and the selection is carried to and from the forecast view.
      </Text>

      {file?.excluded && (!place || file.excluded.includes(place)) && (
        <Text size="sm">
          {file.excluded.map((id) => placeNames.get(id) || id).join(", ")} is
          not scored for this target and season because of issues with its
          reported data, as in CDC&apos;s report.
        </Text>
      )}

      {!selection ? (
        <Center h={300}>
          <Loader />
        </Center>
      ) : selection.total === 0 ? (
        <Text size="sm" c="dimmed">
          No scored forecasts for this location, target and dates.
        </Text>
      ) : (
        <>
          <Text size="sm" c="dimmed" aria-live="polite">
            {listedRows.length} of {selection.modelCount} models, scored on{" "}
            {selection.total.toLocaleString("en-US")} forecasts
            {weeks &&
              ` of the last ${weeks.length} target weeks reported, ending ${formatDate(weeks[0])} to ${formatDate(weeks.at(-1))}`}
            .
          </Text>
          {isEveryPlace && !file.locations.includes("california") && (
            <Text size="sm">
              Note that California is not included in this summary, as it uses a
              different target.{" "}
              <Anchor
                component={Link}
                to={setEvaluationInPathname(
                  buildForecastPath("metrocast_forecasts", "california"),
                  true,
                )}
                inherit
              >
                Go to the California dashboard
              </Anchor>
            </Text>
          )}
          {shown !== "table" && (
            <Group gap="lg" align="flex-end">
              <Control label="Score">
                {shown === "time" ? (
                  <Select
                    size="xs"
                    w={150}
                    data={toOptions(metrics, (key) => METRICS[key].label)}
                    value={metric}
                    onChange={(value) => update({ metric: value })}
                    allowDeselect={false}
                    aria-label="Score"
                  />
                ) : (
                  <SegmentedControl
                    size="xs"
                    data={toOptions(metrics, (key) => METRICS[key].label)}
                    value={metric}
                    onChange={(value) => update({ metric: value })}
                    aria-label="Score"
                  />
                )}
              </Control>
              {shown === "time" && (
                <Control label="Forecasts scored">
                  <SegmentedControl
                    size="xs"
                    data={[
                      { value: "date", label: "Each date" },
                      { value: "1", label: "Cumulative" },
                      { value: "average", label: "Season average" },
                    ]}
                    value={isTotal ? "1" : soFar || "date"}
                    onChange={(value) =>
                      update({ cumulative: value === "date" ? null : value })
                    }
                    aria-label="Forecasts scored"
                  />
                </Control>
              )}
              {shown === "time" && (
                <Control label="By">
                  <SegmentedControl
                    size="xs"
                    data={DATE_GROUPINGS}
                    value={timeBy}
                    onChange={(value) =>
                      update({ time_by: value === "date" ? null : value })
                    }
                    aria-label="Dates of the chart"
                  />
                </Control>
              )}
              {shown === "heatmap" && (
                <Control label="By">
                  <SegmentedControl
                    size="xs"
                    data={groupings}
                    value={by}
                    onChange={(value) => update({ by: value })}
                    aria-label="Columns of the heatmap"
                  />
                </Control>
              )}
              <Box pb={6}>
                {shown === "heatmap" ? (
                  <Group gap="lg">
                    {toggle("Show values", "values", hasValues, "0")}
                    {toggle(
                      "Outline selected models",
                      "outline",
                      isOutlined,
                      "0",
                    )}
                  </Group>
                ) : (
                  // Totals depend on when a model started
                  !isTotal && toggle("Show rank", rankSetting, isRank)
                )}
              </Box>
              <Button
                size="xs"
                variant="default"
                leftSection={<IconDownload size={14} />}
                onClick={() =>
                  downloadChartPng(chartRef.current, downloadName, {
                    useRoute: false,
                  })
                }
              >
                Download PNG
              </Button>
            </Group>
          )}
          {shown === "table" && (
            <Group gap="lg">
              <GradientBar />
              {toggle("Show rank", rankSetting, isRank)}
            </Group>
          )}
          {shown === "table" && (
            <ScoreTable
              rows={listedRows}
              columns={COLUMNS.filter(
                ({ logOnly }) => !logOnly || file.log_wis,
              )}
              isRank={isRank}
              selectedModels={selectedModels}
              setSelectedModels={setSelectedModels}
              file={file}
              modelInfo={modelInfo}
              target={selectedTarget}
            />
          )}
          {shown !== "table" && (
            <div ref={chartRef} data-download-name={downloadName}>
              {shown === "time" && (
                <ScoresOverTime
                  selection={selection}
                  metric={metric}
                  by={timeBy}
                  soFar={soFar}
                  isRank={isRank}
                  selectedModels={plottedModels}
                />
              )}
              {shown === "heatmap" && (
                <ScoreHeatmap
                  selection={selection}
                  metric={metric}
                  by={by}
                  hasValues={hasValues}
                  highlighted={isOutlined ? selectedModels : []}
                  models={[...listedRows]
                    .sort(
                      (a, b) =>
                        toSortable(getDistance(metric, a[metric])) -
                        toSortable(getDistance(metric, b[metric])),
                    )
                    .map(({ model }) => model)}
                  placeNames={placeNames}
                  placeLabels={placeLabels}
                />
              )}
            </div>
          )}
          {shown === "table" && <ModelInfoNote />}
        </>
      )}
      <div>
        <ChartCaption aligned={shown === "time"} />
        {shown === "time" && selection?.total > 0 && (
          <ModelSelector
            models={file.models}
            selectedModels={selectedModels}
            setSelectedModels={setSelectedModels}
            activeModels={scoredModels}
            modelInfo={modelInfo}
            target={selectedTarget}
            scoreRows={rows}
            keyboardShortcut
          />
        )}
      </div>
    </Stack>
  );
};

export default EvaluationView;
