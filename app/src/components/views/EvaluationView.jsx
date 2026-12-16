import { useEffect, useMemo, useState } from "react";
import {
  Alert,
  Box,
  Center,
  Group,
  Loader,
  ScrollArea,
  SegmentedControl,
  Select,
  Slider,
  Stack,
  Table,
  Text,
  Tooltip,
  UnstyledButton,
} from "@mantine/core";
import { IconChevronDown, IconChevronUp } from "@tabler/icons-react";
import ChartCaption from "../ChartCaption";
import { ScoreHeatmap, ScoresOverTime } from "../EvaluationCharts";
import ModelInfo, { ModelInfoNote } from "../ModelInfo";
import ModelSelector from "../ModelSelector";
import { useEvaluation } from "../../hooks/useEvaluation";
import { useEvaluationFile } from "../../hooks/useEvaluationFile";
import { useView } from "../../hooks/useView";
import { isEnsembleEligible } from "../../utils/modelInfo";
import { getModelColor } from "../../config/datasets";
import {
  METRICS,
  clamp,
  evaluateModels,
  selectForecasts,
  tint,
  versusBaseline,
} from "../../utils/evaluation";

const SPANS = ["2", "4", "8"];

const formatDate = (date) =>
  new Date(`${date}T00:00:00Z`).toLocaleDateString("en-US", {
    month: "short",
    day: "numeric",
    year: "numeric",
    timeZone: "UTC",
  });

// On target is fully good; `neutral` points off is neutral
const nearTo = (ideal, neutral) => (value) =>
  clamp(1 - Math.abs(value - ideal) / neutral);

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
        {WIS_PARTS.map(({ key, color }) => (
          <div
            key={key}
            style={{ flex: `${row[key]} 0 0`, background: color }}
          />
        ))}
      </div>
    </Tooltip>
  );
};

const COLUMNS = [
  {
    key: "logRelativeWis",
    label: "Rel. log WIS",
    help: "Log WIS relative to the baseline, comparing models on the forecasts they share. Below 1 is better than the baseline. CDC ranks models by this score.",
    digits: 2,
    goodness: (row) => versusBaseline(row.logRelativeWis),
    logOnly: true,
  },
  {
    key: "relativeWis",
    label: "Rel. WIS",
    help: "WIS relative to the baseline, comparing models on the forecasts they share. Below 1 is better than the baseline.",
    digits: 2,
    goodness: (row) => versusBaseline(row.relativeWis),
  },
  {
    key: "logWis",
    label: "Log WIS",
    help: "Mean WIS of the natural log of admissions plus one, log(x + 1), so large places do not dominate. Lower is better. Color: against the baseline on the same forecasts.",
    digits: 3,
    goodness: (row) => versusBaseline(row.logWisToBaseline),
    logOnly: true,
  },
  {
    key: "wis",
    label: "WIS",
    help: "Mean weighted interval score over all submitted quantiles. Lower is better. Compare models with care when they did not submit the same forecasts. Color: against the baseline on the same forecasts.",
    digits: 2,
    goodness: (row) => versusBaseline(row.wisToBaseline),
  },
  {
    key: "parts",
    label: "WIS breakdown",
    help: "What share of the WIS comes from forecasts too low (underprediction), too high (overprediction), and from the width of the intervals (spread).",
  },
  {
    key: "mae",
    label: "MAE",
    help: "Mean absolute error of the median forecast. Lower is better. Color: against the baseline on the same forecasts.",
    digits: 2,
    goodness: (row) => versusBaseline(row.maeToBaseline),
  },
  {
    key: "coverage50",
    label: "50% coverage",
    help: "How often the 50% interval held the reported value. Ideally 50%.",
    goodness: (row) => nearTo(50, 15)(row.coverage50),
    digits: 0,
    suffix: "%",
  },
  {
    key: "coverage95",
    label: "95% coverage",
    help: "How often the 95% interval held the reported value. Ideally 95%.",
    goodness: (row) => nearTo(95, 5)(row.coverage95),
    digits: 0,
    suffix: "%",
  },
  {
    key: "submittedPercent",
    label: "Submitted",
    help: "Share of the forecasts that can be scored (date, horizon and location) this model submitted.",
    digits: 1,
    suffix: "%",
    highestFirst: true,
  },
];

const Control = ({ label, children }) => (
  <Stack gap={4}>
    <Text size="xs" c="dimmed">
      {label}
    </Text>
    {children}
  </Stack>
);

const ScoreTable = ({ rows, columns, file, modelInfo, target }) => {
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
              <Table.Td style={{ whiteSpace: "nowrap" }}>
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
                    !isEnsembleEligible(modelInfo?.[row.model], target) && {
                      c: "dimmed",
                      fs: "italic",
                    })}
                >
                  {row.model}
                </Text>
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
              {columns.map(({ key, digits, suffix = "", goodness }) =>
                key === "parts" ? (
                  <Table.Td key={key}>
                    <WisParts row={row} />
                  </Table.Td>
                ) : (
                  <Table.Td
                    key={key}
                    ta="right"
                    style={{
                      fontVariantNumeric: "tabular-nums",
                      background: goodness && tint(goodness(row)),
                    }}
                  >
                    {Number.isFinite(row[key])
                      ? `${row[key].toFixed(digits)}${suffix}`
                      : "–"}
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

const toOptions = (values, label = (value) => value) =>
  values.map((value) => ({ value, label: label(value) }));

// Every model's scores for a season, over the dates, horizons and places
// picked: a table, the season over time, or a heatmap.
const EvaluationView = ({ location }) => {
  const {
    currentDataset,
    metadata,
    metrocastSpan,
    selectedModels,
    selectedTarget,
  } = useView();
  const {
    shown,
    show,
    getSetting: get,
    updateSettings: update,
    isEveryPlace,
  } = useEvaluation();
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
  const from = span
    ? dates[Math.max(0, dates.length - Number(span))]
    : pickDate("from", dates[0]);
  const to = span ? dates.at(-1) : pickDate("to", dates.at(-1));
  const isWholeSeason = from === dates[0] && to === dates.at(-1);

  const horizons = (file?.horizons || []).map(String);
  const horizon = horizons.includes(get("horizon")) ? get("horizon") : null;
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
  const minSubmitted = Math.min(100, Math.max(0, Number(get("min")) || 0));
  // The slider follows the pointer; the scores wait for its release
  const [sliderValue, setSliderValue] = useState(minSubmitted);
  useEffect(() => setSliderValue(minSubmitted), [minSubmitted]);

  const selection = useMemo(
    () =>
      file &&
      selectForecasts(file, {
        from,
        to,
        horizon,
        location: place,
        minSubmitted,
      }),
    [file, from, to, horizon, place, minSubmitted],
  );
  const rows = useMemo(
    () => (selection ? evaluateModels(selection) : []),
    [selection],
  );

  // Targets without log scores only have the WIS
  const metrics = Object.keys(METRICS).filter(
    (key) =>
      file?.[METRICS[key].scores] &&
      (shown !== "heatmap" || METRICS[key].relative),
  );
  const metric = metrics.includes(get("metric")) ? get("metric") : metrics[0];
  const groupings = [
    ...(place ? [] : [{ value: "place", label: "Place" }]),
    { value: "date", label: "Forecast date" },
    { value: "horizon", label: "Horizon" },
  ];
  const by = groupings.some(({ value }) => value === get("by"))
    ? get("by")
    : groupings[0].value;

  // The models plotted: those of the forecast chart, and the baseline, until
  // others are picked here
  const pickedModels = get("models")?.split(",");
  const plottedModels = useMemo(() => {
    if (!file) return [];
    if (pickedModels)
      return pickedModels.filter((model) => file.models.includes(model));
    const fromChart = selectedModels.filter((model) =>
      file.models.includes(model),
    );
    return [
      ...new Set([
        file.baseline,
        ...(fromChart.length ? fromChart : [file.ensemble]),
      ]),
    ];
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [file, get("models"), selectedModels]);
  const scoredModels = useMemo(
    () => new Set(rows.map(({ model }) => model)),
    [rows],
  );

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
          " over the full season: switch to 4 weeks"}
        .
      </Text>
    );
  }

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
        <Control label="Forecast dates">
          <Group gap="xs">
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
              aria-label="Forecast dates"
            />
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
        {hasPlaces && (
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
                update({ place: value === "every" ? null : value })
              }
              aria-label="Places"
            />
          </Control>
        )}
        <Control
          label={`Only models that submitted at least ${sliderValue}% of forecasts`}
        >
          <Slider
            w={280}
            h={26}
            size="sm"
            min={0}
            max={100}
            step={5}
            label={null}
            value={sliderValue}
            onChange={setSliderValue}
            onChangeEnd={(value) => update({ min: value || null })}
            thumbLabel="Minimum % of forecasts submitted"
          />
        </Control>
      </Group>

      <Text size="xs" c="dimmed" maw={820}>
        Models skip some dates and places. Relative scores compare two models at
        a time, only on the forecasts both made, then average over all pairs
        (CDC&apos;s method). The other columns can cover easier or harder weeks
        for some models.
        {isMetrocast && (
          <b>
            {" "}
            {forecastSpan === "4wk"
              ? "Only the 4-week-ahead forecasts (horizons 0–3) are scored, for long-term models too."
              : "Long-term models' weekly forecasts are scored on the weeks reported so far; their peak forecasts are not scored."}
          </b>
        )}
      </Text>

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
            {rows.length} of {selection.modelCount} models, scored on{" "}
            {selection.total.toLocaleString("en-US")} forecasts (date × horizon
            × place).
          </Text>
          {shown !== "table" && (
            <Group gap="lg" align="flex-end">
              <Control label="Score">
                <SegmentedControl
                  size="xs"
                  data={toOptions(metrics, (key) => METRICS[key].label)}
                  value={metric}
                  onChange={(value) => update({ metric: value })}
                  aria-label="Score"
                />
              </Control>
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
            </Group>
          )}
          {shown === "table" && (
            <ScoreTable
              rows={rows}
              columns={COLUMNS.filter(
                ({ logOnly }) => !logOnly || file.log_wis,
              )}
              file={file}
              modelInfo={metadata?.model_info}
              target={selectedTarget}
            />
          )}
          {shown === "time" && (
            <ScoresOverTime
              selection={selection}
              metric={metric}
              selectedModels={plottedModels}
            />
          )}
          {shown === "heatmap" && (
            <ScoreHeatmap
              selection={selection}
              metric={metric}
              by={by}
              models={[...rows]
                .sort(
                  (a, b) => (a[metric] || Infinity) - (b[metric] || Infinity),
                )
                .map(({ model }) => model)}
              placeNames={placeNames}
            />
          )}
          {shown !== "time" && (
            <div>
              <Text size="xs" c="dimmed">
                Colors:{" "}
                {[
                  ["better", 1],
                  ["worse", -1],
                ].map(([label, goodness]) => (
                  <Box
                    key={label}
                    component="span"
                    px={6}
                    mr={4}
                    style={{ background: tint(goodness), borderRadius: 3 }}
                  >
                    {label}
                  </Box>
                ))}
                than {file.baseline}
                {shown === "table"
                  ? " for WIS and MAE; close to or far from the interval's level for coverage."
                  : "; blank where a model has no forecast. Best models first."}
              </Text>
              {shown === "table" && <ModelInfoNote />}
            </div>
          )}
        </>
      )}
      <div>
        <ChartCaption aligned={shown === "time"} />
        {shown === "time" && selection?.total > 0 && (
          <ModelSelector
            models={file.models}
            selectedModels={plottedModels}
            setSelectedModels={(models) =>
              update({ models: models.length ? models.join(",") : null })
            }
            activeModels={scoredModels}
            modelInfo={metadata?.model_info}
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
