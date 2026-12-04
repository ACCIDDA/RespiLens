import { useMemo, useRef, useState } from "react";
import { normalizeCountyBasename } from "../../utils/nsspGeo";
import Plot from "react-plotly.js";
import { IconDownload } from "@tabler/icons-react";
import {
  Button,
  Group,
  SegmentedControl,
  Select,
  SimpleGrid,
  Stack,
  Text,
  useMantineColorScheme,
} from "@mantine/core";
import NSSPGeoMap from "../NSSPGeoMap";
import SummaryPlotDownload, {
  SummaryDownloadButton,
} from "./SummaryPlotDownload";
import { downloadSummaryMapPng } from "./downloadSummaryMapPng";
import { downloadSummaryComparisonPdf } from "./downloadSummaryComparisonPdf";
import {
  NSSP_MAP_COLORS,
  NSSP_MAP_HEIGHTS,
  SUMMARY_US_MAP_INSETS,
} from "../../utils/nsspMap";
import {
  PLOT_CONFIG,
  getBaseChartLayout,
  getChartInk,
  shiftDateStringByDays,
} from "../../constants/chart";

// A snapshot row is [latest reported value, ensemble median at horizons
// 0-3]; the latest reported week is the one before the forecast date, so
// horizons 1-3 are the 2-4 weeks after it. Every label says which it is.
const WHEN = [
  { index: 0, weeks: 0, label: "Reported" },
  { index: 2, weeks: 2, label: "Forecast" },
  { index: 3, weeks: 3, label: "Forecast" },
  { index: 4, weeks: 4, label: "Forecast" },
];
const PALETTE = [
  "#eff3ff",
  "#c6dbef",
  "#9ecae1",
  "#6baed6",
  "#3182bd",
  "#08519c",
];
export const FOCUS_COLOR = "#e03131";
export const SELECTED_COLOR = "#f08c00";
// The other peers' reported values
export const PEER_COLOR = "#adb5bd";
// The reference (the United States among states, the state among its
// districts): a dot of its own color, like the highlighted peers
export const REFERENCE_COLOR = "#7048e8";

// A colored dot, as in the charts, for the text that explains them
export const Dot = ({ color }) => (
  <Text span c={color} fw={700} inherit>
    ●
  </Text>
);
const REFERENCE = "__reference";

const shortDate = (date) =>
  new Date(`${date}T00:00:00`).toLocaleDateString(undefined, {
    month: "short",
    day: "numeric",
  });

// How far a forecast week is past the latest reported week
const ahead = (weeks, short = false) =>
  `${weeks} ${short ? "wk" : weeks === 1 ? "week" : "weeks"} ahead`;

const ordinal = (n) => {
  const suffixes = ["th", "st", "nd", "rd"];
  const v = n % 100;
  return `${n}${suffixes[(v - 20) % 10] || suffixes[v] || suffixes[0]}`;
};

/**
 * Where one location sits among its peers (states, or a state's districts):
 * a map colored by the latest reported value or the forecast 2-4 weeks
 * later, a sentence on the clicked location's rank, and every peer's change
 * from reported to forecast 4 weeks later.
 *
 * rows: {key: snapshot row}; names: {key: name}; focus: the summary's key
 * (highlighted); geo: features for the map; featureRow(feature) -> key;
 * reference: a row shown for context but not ranked (the US).
 */
const SummaryComparison = ({
  rows,
  names,
  focus,
  reference,
  date,
  geo,
  featureRow,
  projection,
  format,
  suffix = "",
  axisTitle,
  filename,
  peers,
  reportStateName,
  // States: a compact strip first, the full ranking on demand. Districts
  // are few, so they always show the ranking.
  collapsible = false,
}) => {
  const { colorScheme } = useMantineColorScheme();
  const national = peers === "states";
  const comparisonPeers = national ? "locations" : peers;
  const [when, setWhen] = useState("0");
  const [selected, setSelected] = useState(null);
  const [expanded, setExpanded] = useState(!collapsible);
  const mapRef = useRef(null);
  const [mapDownloadError, setMapDownloadError] = useState(false);
  const [reportStatus, setReportStatus] = useState("idle");
  const { index, weeks } = WHEN.find((w) => String(w.index) === when);
  const observedWeek = shiftDateStringByDays(date, -7);
  const weekLabel = (n) =>
    shortDate(shiftDateStringByDays(observedWeek, 7 * n));

  // Ranked by the shown week's value, highest first
  const ranked = useMemo(
    () =>
      Object.keys(rows)
        .filter((key) => rows[key][index] != null)
        .sort((a, b) => rows[b][index] - rows[a][index]),
    [rows, index],
  );
  const max = useMemo(
    () =>
      Math.max(
        ...Object.values(rows).flatMap((r) => r.filter((v) => v != null)),
        0,
      ),
    [rows],
  );
  const binOf = (value) =>
    Math.min(
      PALETTE.length - 1,
      Math.floor((value / (max || 1)) * PALETTE.length),
    );
  const fill = (feature, column = index) => {
    const value = rows[featureRow(feature)]?.[column];
    return value == null ? NSSP_MAP_COLORS.unavailable : PALETTE[binOf(value)];
  };

  // The reference's sentence: reported or forecast, and where it heads
  const describeReference = (
    { index: column, weeks: offset } = { index, weeks },
  ) => {
    const row = reference.row;
    const value = row[column];
    const week = `the week ending ${weekLabel(offset)}`;
    if (value == null)
      return `${reference.name}: no ${offset ? "forecast" : "reported value"} for ${week}.`;
    if (offset)
      return `${reference.name}: forecast ${format(value)} for ${week} (${ahead(offset)}).`;
    let text = `${reference.name}: reported ${format(value)} for ${week}.`;
    if (row[4] != null)
      text += ` Forecast ${format(row[4])} for the week ending ${weekLabel(4)} (${ahead(4)}, ${row[4] >= row[0] ? "+" : ""}${Math.round((row[4] / (row[0] || 1) - 1) * 100)}%).`;
    return text;
  };

  const describe = (
    key,
    { index: column, weeks: offset, ranked: ranks } = { index, weeks, ranked },
  ) => {
    const value = rows[key]?.[column];
    const week = `the week ending ${weekLabel(offset)}`;
    if (value == null)
      return `${names[key]}: no ${offset ? "forecast" : "reported value"} for ${week}.`;
    const rank = `${ordinal(ranks.indexOf(key) + 1)} highest of ${ranks.length} ${comparisonPeers}`;
    if (offset)
      return `${names[key]}: forecast ${format(value)} for ${week} (${ahead(offset)}), ${rank}.`;
    const reported = rows[key][0];
    const forecast = rows[key][4];
    let text = `${names[key]}: reported ${format(value)} for ${week}, ${rank}.`;
    if (forecast != null)
      text += ` Forecast ${format(forecast)} for the week ending ${weekLabel(4)} (${ahead(4)}, ${forecast >= reported ? "+" : ""}${Math.round((forecast / (reported || 1) - 1) * 100)}%).`;
    return text;
  };

  // Reported → forecast 4 weeks later, every peer, lowest at the bottom
  const chart = useMemo(() => {
    // The reference is ranked among the peers in the full ranking
    const all = reference ? { ...rows, [REFERENCE]: reference.row } : rows;
    const order = Object.keys(all)
      .filter((key) => all[key][0] != null)
      .sort((a, b) => all[a][0] - all[b][0]);
    const label = (key) =>
      key === REFERENCE
        ? `<b><i>${reference.name}</i></b>`
        : key === focus
          ? `<b>${names[key]}</b>`
          : names[key];
    const ref = reference?.row;
    const color = (key, base) =>
      key === REFERENCE
        ? REFERENCE_COLOR
        : key === focus
          ? FOCUS_COLOR
          : key === selected
            ? SELECTED_COLOR
            : base;
    const ink = getChartInk(colorScheme);
    const y = order.map(label);
    // Strip: one dot per peer on two rows (reported, forecast), names on
    // hover. A fixed small jitter keeps neighbours apart; the highlighted
    // ones sit on the row's line, drawn last so they stay on top.
    const highlighted = [selected, focus].filter((k) => k && rows[k]);
    // The reference has its own trace below
    const stripOrder = [
      ...order.filter((k) => k !== REFERENCE && !highlighted.includes(k)),
      ...highlighted,
    ];
    const jitter = (key) => {
      const hash = [...key].reduce(
        (h, c) => (h * 31 + c.charCodeAt(0)) >>> 0,
        7,
      );
      return highlighted.includes(key) ? 0 : ((hash % 100) / 100 - 0.5) * 0.4;
    };
    const stripRow = (col, row, name, symbol, base) => ({
      name,
      x: stripOrder.map((k) => rows[k][col]),
      y: stripOrder.map((k) => row + jitter(k)),
      customdata: stripOrder,
      text: stripOrder.map((k) => names[k]),
      mode: "markers",
      marker: {
        symbol,
        size: stripOrder.map((k) => (highlighted.includes(k) ? 12 : 8)),
        color: stripOrder.map((k) => color(k, base)),
        opacity: stripOrder.map((k) => (highlighted.includes(k) ? 1 : 0.65)),
        line: { color: "#fff", width: 1 },
      },
      hovertemplate: `<b>%{text}</b><br>${name}: %{x:.2f}${suffix}<extra></extra>`,
    });
    const strip = [
      // The highlighted peers' move from reported to forecast
      ...highlighted.map((k) => ({
        name: names[k],
        x: [rows[k][0], rows[k][4]],
        y: [1, 0],
        mode: "lines",
        line: { color: color(k), width: 1.5, dash: "dot" },
        hoverinfo: "skip",
      })),
      stripRow(
        0,
        1,
        `Reported, week ending ${weekLabel(0)}`,
        "circle",
        PEER_COLOR,
      ),
      stripRow(
        4,
        0,
        `Forecast, week ending ${weekLabel(4)} (${ahead(4)})`,
        "diamond",
        PALETTE[4],
      ),
      // The reference, reported to forecast, drawn like a highlighted peer
      ...(ref
        ? [
            {
              name: reference.name,
              x: [ref[0], ref[4]],
              y: [1, 0],
              mode: "lines+markers",
              line: { color: REFERENCE_COLOR, width: 1.5, dash: "dot" },
              marker: {
                symbol: ["circle", "diamond"],
                size: 12,
                color: REFERENCE_COLOR,
                line: { color: "#fff", width: 1 },
              },
              text: [
                `Reported, week ending ${weekLabel(0)}`,
                `Forecast, week ending ${weekLabel(4)} (${ahead(4)})`,
              ],
              hovertemplate: `<b>${reference.name}</b><br>%{text}: %{x:.2f}${suffix}<extra></extra>`,
            },
          ]
        : []),
    ];
    return {
      strip,
      // Compact rows: every label shown, small markers
      height: 56 + 12 * order.length,
      labels: y,
      data: [
        {
          x: order.flatMap((k) => [all[k][0], all[k][4], null]),
          y: order.flatMap((k) => [label(k), label(k), null]),
          mode: "lines",
          line: { color: ink.grid, width: 2 },
          hoverinfo: "skip",
          showlegend: false,
        },
        {
          x: order.map((k) => all[k][0]),
          y,
          customdata: order,
          mode: "markers",
          name: `Reported, week ending ${weekLabel(0)}`,
          marker: { size: 6, color: order.map((k) => color(k, PEER_COLOR)) },
          hovertemplate: `%{y}<br>Reported, week ending ${weekLabel(0)}: %{x:.2f}${suffix}<extra></extra>`,
        },
        {
          x: order.map((k) => all[k][4]),
          y,
          customdata: order,
          mode: "markers",
          name: `Forecast, week ending ${weekLabel(4)} (${ahead(4)}, ensemble median)`,
          marker: {
            size: 7,
            symbol: "diamond",
            color: order.map((k) => color(k, PALETTE[4])),
          },
          hovertemplate: `%{y}<br>Forecast, week ending ${weekLabel(4)} (${ahead(4)}): %{x:.2f}${suffix}<extra></extra>`,
        },
      ],
    };
  }, [rows, names, focus, selected, colorScheme, suffix, reference]); // eslint-disable-line react-hooks/exhaustive-deps

  const peer = national ? "state" : "district";
  const comparisonType = national ? "national" : "district";
  // Every peer but the summary's own, by name
  const compareOptions = useMemo(
    () =>
      Object.keys(rows)
        .filter((key) => key !== focus && names[key])
        .map((key) => ({ value: key, label: names[key] }))
        .sort((a, b) => a.label.localeCompare(b.label)),
    [rows, names, focus],
  );
  const base = getBaseChartLayout(colorScheme, { compact: true });
  const rankingLayout = {
    ...base,
    margin: { l: 10, r: 10, t: 28, b: 24 },
    hovermode: "closest",
    showlegend: true,
    legend: {
      ...base.legend,
      orientation: "h",
      x: 0,
      y: 1.01,
      yanchor: "bottom",
      font: { size: 11 },
    },
    xaxis: {
      ...base.xaxis,
      rangemode: "tozero",
      ticksuffix: suffix,
      automargin: true,
      title: { text: axisTitle, font: { size: 11 } },
    },
    yaxis: {
      ...base.yaxis,
      automargin: true,
      type: "category",
      tickmode: "array",
      tickvals: chart.labels,
      ticktext: chart.labels,
      tickfont: { ...base.yaxis.tickfont, size: 9 },
      ticklen: 3,
    },
  };
  // Every peer ranked, reported → forecast: beside the map for districts,
  // full width under it for states once expanded
  const rankingChart = (
    <Plot
      style={{ width: "100%", height: chart.height + 20 }}
      data={chart.data}
      useResizeHandler
      layout={rankingLayout}
      config={{ ...PLOT_CONFIG }}
      onClick={(event) => {
        const key = event.points?.[0]?.customdata;
        if (key && key !== REFERENCE) setSelected(key);
      }}
    />
  );
  const legendEdges = PALETTE.map((_, i) => format((max * i) / PALETTE.length));
  const mapLegend = [
    ...PALETTE.map((color, i) => ({ color, label: legendEdges[i] })),
    { color: NSSP_MAP_COLORS.unavailable, label: "No data" },
  ];
  const mapTitle =
    projection === "usa"
      ? "National comparison map"
      : "District comparison map";
  const handleMapDownload = async () => {
    const map = mapRef.current?.querySelector("svg");
    if (!map) return;

    const mapWeek = shiftDateStringByDays(observedWeek, 7 * weeks);
    const period = weeks ? `Forecast ${ahead(weeks, true)}` : "Reported";
    setMapDownloadError(false);
    try {
      await downloadSummaryMapPng(map, {
        filename: `${filename} ${peers} map ${axisTitle} ${period} ${mapWeek}`,
        title: mapTitle,
        subtitle: `${axisTitle} · ${period}, week ending ${mapWeek}`,
        legend: mapLegend,
      });
    } catch {
      setMapDownloadError(true);
    }
  };

  const handleReportDownload = async () => {
    setReportStatus("loading");
    try {
      const map = mapRef.current?.querySelector("svg");
      const periods = WHEN.map((period) => {
        const { index: column, weeks: offset } = period;
        const entries = Object.entries(rows)
          .sort(
            ([, a], [, b]) =>
              (b[column] ?? -Infinity) - (a[column] ?? -Infinity),
          )
          .map(([key, values]) => ({
            key,
            name: names[key],
            value: values[column],
            reported: values[0],
          }));

        const comparable = entries.filter(
          ({ value, reported }) => value != null && reported != null,
        );
        const higher = comparable.filter(
          ({ value, reported }) => value > reported,
        ).length;
        const lower = comparable.filter(
          ({ value, reported }) => value < reported,
        ).length;
        const trend = offset
          ? comparable.length
            ? `Compared with the latest reported week, ${higher} forecast higher, ${lower} lower, and ${comparable.length - higher - lower} unchanged (${comparable.length} ${comparisonPeers} with both values).`
            : `No ${comparisonPeers} have both reported and forecast values for this comparison.`
          : entries[0]?.value != null
            ? `Highest reported ${peer} value: ${entries[0].name} (${format(entries[0].value)}).`
            : `No ${peer} has a reported value for this week.`;

        const mapSnapshot = map?.cloneNode(true);
        if (mapSnapshot) {
          const colors = new Map(
            geo.features.map((feature) => [
              String(feature.properties.GEOID),
              fill(feature, column),
            ]),
          );
          for (const path of mapSnapshot.querySelectorAll(
            "[data-feature-key]",
          )) {
            path.setAttribute(
              "fill",
              colors.get(path.dataset.featureKey) ??
                NSSP_MAP_COLORS.unavailable,
            );
            path.style.removeProperty("fill");
          }
          for (const callout of mapSnapshot.querySelectorAll(
            "[data-feature-callout]",
          )) {
            const color = colors.get(callout.dataset.featureCallout);
            callout
              .querySelector("circle")
              ?.setAttribute("fill", color ?? NSSP_MAP_COLORS.unavailable);
          }
        }
        return {
          label: offset ? `Forecast ${ahead(offset)}` : "Latest reported week",
          week: shiftDateStringByDays(observedWeek, 7 * offset),
          descriptions: [
            focus &&
              describe(focus, {
                ...period,
                ranked: entries
                  .filter(({ value }) => value != null)
                  .map(({ key }) => key),
              }),
            reference && describeReference(period),
            trend,
          ].filter(Boolean),
          map: mapSnapshot,
          forecast: offset > 0,
          rows: entries.map(({ name, value, reported }) => ({
            name,
            value: value == null ? "No data" : format(value),
            change:
              value != null && reported > 0
                ? `${value >= reported ? "+" : ""}${Math.round((value / reported - 1) * 100)}%`
                : "n/a",
          })),
        };
      });
      await downloadSummaryComparisonPdf({
        title: `${reportStateName} ${national ? "national comparison" : "MetroCast district comparison"}`,
        national,
        date,
        axisTitle,
        filename: `${filename} ${national ? "national comparison" : "metrocast district comparison"} ${national ? axisTitle : ""} all weeks`,
        periods,
        mapLegend,
        chart: { data: chart.data, layout: rankingLayout },
        chartLabels: chart.labels,
        colorScheme,
        referenceName: reference?.name,
        focusName: names[focus],
        selectedName: names[selected],
      });
      setReportStatus("idle");
    } catch {
      setReportStatus("error");
    }
  };

  return (
    <Stack gap="xs">
      {reportStateName && (
        <Group gap="xs" justify="flex-end">
          {reportStatus === "error" && (
            <Text size="xs" c="red" role="alert">
              Could not download the {comparisonType} comparison. Try again.
            </Text>
          )}
          <Button
            size="xs"
            variant="light"
            leftSection={<IconDownload size={16} />}
            loading={reportStatus === "loading"}
            onClick={handleReportDownload}
          >
            Download {comparisonType} comparison as PDF
          </Button>
        </Group>
      )}
      <Group justify="space-between" wrap="wrap">
        <SegmentedControl
          size="xs"
          value={when}
          onChange={setWhen}
          data={WHEN.map((w) => ({
            value: String(w.index),
            label: w.weeks
              ? `${w.label} ${weekLabel(w.weeks)} (${ahead(w.weeks, true)})`
              : `${w.label} ${weekLabel(w.weeks)}`,
          }))}
          aria-label="Week shown on the map (week ending)"
        />
        <Group gap={2} wrap="nowrap" aria-label="Map color scale">
          {PALETTE.map((c, i) => (
            <Stack key={c} gap={0} align="center">
              <div
                style={{
                  width: 34,
                  height: 10,
                  background: c,
                  border: "1px solid #ccc",
                }}
              />
              <Text size="10px" c="dimmed">
                {legendEdges[i]}
              </Text>
            </Stack>
          ))}
        </Group>
      </Group>
      <SimpleGrid cols={{ base: 1, md: 2 }} spacing="md">
        <div>
          {geo?.features?.length > 0 && (
            <Group gap="xs" justify="flex-end">
              {mapDownloadError && (
                <Text size="xs" c="red" role="alert">
                  Could not download the map. Try again.
                </Text>
              )}
              <SummaryDownloadButton
                label={mapTitle.toLowerCase()}
                onClick={handleMapDownload}
              />
            </Group>
          )}
          <div ref={mapRef}>
            <NSSPGeoMap
              featureCollection={geo}
              height={NSSP_MAP_HEIGHTS[projection]}
              projectionKind={projection}
              featureInsets={
                projection === "usa" ? SUMMARY_US_MAP_INSETS : undefined
              }
              getFeatureKey={(f) => f.properties.GEOID}
              getFeatureLabel={(f) =>
                names[featureRow(f)]
                  ? describe(featureRow(f))
                  : f.properties.NAME
              }
              getFeatureFill={fill}
              isFeatureClickable={(f) => Boolean(rows[featureRow(f)])}
              onFeatureClick={(f) => setSelected(featureRow(f))}
              getFeatureCallout={(f) =>
                projection === "usa" &&
                [focus, selected].includes(featureRow(f))
                  ? {
                      label: featureRow(f),
                      offset: featureRow(f) === "PR" ? [0, -32] : [0, 0],
                      hideInExport: featureRow(f) === focus,
                      // Same color as the state's dot in the text and charts
                      color:
                        featureRow(f) === focus ? FOCUS_COLOR : SELECTED_COLOR,
                    }
                  : null
              }
            />
          </div>
        </div>
        <Stack gap={4}>
          {focus && (
            <Text size="sm">
              <Dot color={FOCUS_COLOR} /> {describe(focus)}
            </Text>
          )}
          {selected && selected !== focus && (
            <Text size="sm">
              <Dot color={SELECTED_COLOR} /> {describe(selected)}
            </Text>
          )}
          {reference && (
            <Text size="sm">
              <Dot color={REFERENCE_COLOR} /> {describeReference()}
            </Text>
          )}
          <Group gap="xs" wrap="nowrap" align="center">
            <Select
              size="xs"
              w={220}
              searchable
              clearable
              placeholder={`Compare with another ${peer}`}
              aria-label={`Compare with another ${peer}`}
              leftSection={selected && <Dot color={SELECTED_COLOR} />}
              value={selected && selected !== focus ? selected : null}
              onChange={setSelected}
              data={compareOptions}
            />
            <Text size="xs" c="dimmed">
              or click one on the map
            </Text>
          </Group>
          {!collapsible && rankingChart}
          {!expanded && (
            <SummaryPlotDownload
              compact
              label="national comparison preview"
              filename={`${filename} ${peers} comparison ${axisTitle}`}
            >
              <Plot
                style={{ width: "100%", height: 170 }}
                data={chart.strip}
                useResizeHandler
                layout={{
                  ...base,
                  margin: { l: 10, r: 10, t: 8, b: 24 },
                  hovermode: "closest",
                  showlegend: false,
                  xaxis: {
                    ...base.xaxis,
                    rangemode: "tozero",
                    ticksuffix: suffix,
                    automargin: true,
                    title: { text: axisTitle, font: { size: 11 } },
                  },
                  yaxis: {
                    ...base.yaxis,
                    automargin: true,
                    range: [-0.5, 1.5],
                    tickvals: [0, 1],
                    ticktext: [
                      `Forecast, ${weekLabel(4)} (${ahead(4, true)})`,
                      `Reported, ${weekLabel(0)}`,
                    ],
                    showgrid: false,
                    zeroline: false,
                  },
                }}
                config={{ ...PLOT_CONFIG }}
                onClick={(event) => {
                  const key = event.points?.[0]?.customdata;
                  if (key) setSelected(key);
                }}
              />
            </SummaryPlotDownload>
          )}
          {collapsible && (
            <Button
              variant="subtle"
              size="compact-sm"
              w="fit-content"
              onClick={() => setExpanded((e) => !e)}
            >
              {expanded ? "Show less" : `Show the ranking of all ${peers}`}
            </Button>
          )}
        </Stack>
      </SimpleGrid>
      {collapsible && expanded && (
        <SummaryPlotDownload
          label="national comparison ranking"
          filename={`${filename} ${peers} ranking ${axisTitle}`}
        >
          {rankingChart}
        </SummaryPlotDownload>
      )}
    </Stack>
  );
};

const METRICS = {
  ed: {
    label: "ED visits (%)",
    axis: "Share of emergency department visits",
    format: (v) => `${v.toFixed(2)}%`,
  },
  hosp: {
    label: "Hospital admissions per 100k",
    axis: "Weekly hospital admissions per 100,000 people",
    format: (v) => v.toFixed(1),
  },
};

// The state among all states, by ED visits or admissions per 100,000
export const StateComparison = ({
  day,
  snapshot,
  geo,
  stateCode,
  date,
  filename,
}) => {
  // Only the measures the state has (Puerto Rico: admissions only)
  const available = Object.keys(METRICS).filter((m) => day?.[m]?.[stateCode]);
  const [chosen, setMetric] = useState("ed");
  const metric = available.includes(chosen) ? chosen : (available[0] ?? chosen);
  const { US, ...rows } = day?.[metric] || {};
  const names = useMemo(
    () =>
      Object.fromEntries(
        Object.entries(snapshot.states).map(([k, s]) => [k, s.name]),
      ),
    [snapshot],
  );
  return (
    <Stack gap="xs">
      <SegmentedControl
        size="xs"
        w="fit-content"
        value={metric}
        onChange={setMetric}
        data={Object.entries(METRICS).map(([value, m]) => ({
          value,
          label: m.label,
          disabled: !available.includes(value),
        }))}
        aria-label="Measure compared"
      />
      {rows[stateCode] ? (
        <SummaryComparison
          rows={rows}
          names={names}
          focus={stateCode}
          reference={US && { name: "United States", row: US }}
          date={date}
          geo={geo}
          featureRow={(f) => f.properties.STUSAB}
          projection="usa"
          format={METRICS[metric].format}
          suffix={metric === "ed" ? "%" : ""}
          axisTitle={METRICS[metric].axis}
          filename={filename}
          peers="states"
          reportStateName={names[stateCode] ?? stateCode}
          collapsible
        />
      ) : (
        <Text size="sm" c="dimmed" fs="italic">
          No comparison for this date.
        </Text>
      )}
    </Stack>
  );
};

// The state's MetroCast districts against each other, by flu ED visits or
// (California) admissions per 100,000; the map colors each county by its
// district
export const DistrictComparison = ({
  day,
  snapshot,
  geo,
  stateCode,
  date,
  filename,
}) => {
  const { rows, names, countyDistrict, metric } = useMemo(() => {
    const subs = Object.entries(snapshot.subLocations).filter(
      ([, s]) => s.state === stateCode,
    );
    const kind = subs.some(([k]) => day?.hospSub?.[k]) ? "hospSub" : "edSub";
    return {
      metric: kind === "hospSub" ? "hosp" : "ed",
      rows: Object.fromEntries(
        subs.filter(([k]) => day?.[kind]?.[k]).map(([k]) => [k, day[kind][k]]),
      ),
      names: Object.fromEntries(subs.map(([k, s]) => [k, s.name])),
      countyDistrict: Object.fromEntries(
        subs.flatMap(([k, s]) =>
          s.counties.map((c) => [normalizeCountyBasename(c), k]),
        ),
      ),
    };
  }, [snapshot, day, stateCode]);
  if (!Object.keys(rows).length) return null;
  const state = day?.[metric]?.[stateCode];
  return (
    <SummaryComparison
      rows={rows}
      names={names}
      reference={
        state && { name: snapshot.states[stateCode]?.name, row: state }
      }
      date={date}
      geo={geo}
      featureRow={(f) =>
        countyDistrict[normalizeCountyBasename(f.properties.BASENAME)]
      }
      projection="state"
      format={METRICS[metric].format}
      suffix={metric === "ed" ? "%" : ""}
      axisTitle={METRICS[metric].axis}
      filename={filename}
      peers="districts"
      reportStateName={snapshot.states[stateCode]?.name ?? stateCode}
    />
  );
};

export default SummaryComparison;
