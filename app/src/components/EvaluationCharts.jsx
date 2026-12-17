import { useMemo } from "react";
import { Group, ScrollArea, Text, useMantineColorScheme } from "@mantine/core";
import Plot from "react-plotly.js";
import { getModelStyle } from "../config/datasets";
import {
  PLOT_CONFIG,
  RANGESLIDER_STYLE,
  getBaseChartLayout,
  getChartInk,
  getRangeSelector,
  shiftDateStringByDays,
} from "../constants/chart";
import { useChartReset } from "../hooks/useChartReset";
import { usePersistentXRange } from "../hooks/usePersistentXRange";
import { useView } from "../hooks/useView";
import GradientBar from "./GradientBar";
import {
  METRICS,
  SCORE_COLORS,
  getDistance,
  getGradient,
  getRankLabels,
  getRanks,
  scoreBy,
} from "../utils/evaluation";
import { copyRange, getRelayoutXRange } from "../utils/plotRange";

const RATIO_TICKS = [0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5, 10];

const RANK_TICKS = [1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100];

const getYRange = (traces, [start, end], isRatio, isRank, atLeast) => {
  const values = traces.flatMap(({ x, y }) =>
    y.filter(
      (value, i) => value !== null && x[i] >= start && x[i].slice(0, 10) <= end,
    ),
  );
  if (!values.length) return undefined;
  // Room at the top for the legend
  const max = Math.max(...values, atLeast || 0);
  // The first rank is at the top
  if (isRank) return [max + 0.5, 1 - 0.2 * Math.max(max, 5)];
  if (!isRatio) return [0, max * 1.2];
  const low = Math.log10(Math.min(...values, 0.9));
  const high = Math.log10(Math.max(max, 1.1));
  return [low - 0.04, high + 0.2 * (high - low)];
};

// A metric for each forecast date (or target end date, `by`) of the season, one line per model: like the
// forecast charts, with the dates picked as the first window. `soFar`: "total"
// or "average" from the first date picked; totals start at zero a week before a
// model's first forecast
export const ScoresOverTime = ({
  selection,
  metric,
  by,
  soFar,
  isRank: isRankPicked,
  selectedModels,
}) => {
  const { colorScheme } = useMantineColorScheme();
  const { colorSeed, showLegend, viewType } = useView();
  const { file, options } = selection;
  const { label, totalLabel, relative, nominal } = METRICS[metric];
  const isTotal = soFar === "total";
  // Totals depend on when a model started, so they aren't ranked
  const isRank = isRankPicked && !isTotal;
  const isRatio = relative && !isRank && !isTotal;
  const isPercent = METRICS[metric].isPercent && !isRank && !isTotal;
  const reference = isRatio ? 1 : isPercent ? nominal : null;

  const {
    groups: dates,
    values: scores,
    isPartial,
  } = useMemo(
    () => scoreBy(selection, by, metric, { wholeSeason: true, soFar }),
    [selection, by, metric, soFar],
  );
  // Among every model scored for that date, plotted or not
  const { values, counts } = useMemo(() => {
    if (!isRank) return { values: scores };
    const models = [...scores.keys()];
    const ranks = dates.map((_, i) =>
      getRanks(
        models.map((model) => getDistance(metric, scores.get(model)[i])),
      ),
    );
    return {
      values: new Map(
        models.map((model, m) => [model, ranks.map((rank) => rank[m])]),
      ),
      counts: ranks.map((rank) => rank.filter(Boolean).length),
    };
  }, [isRank, scores, dates, metric]);
  const traces = useMemo(
    () =>
      selectedModels
        .filter((model) => values.has(model))
        .map((model) => {
          const { color, dashed, marker } = getModelStyle(model, {
            shownModels: selectedModels,
            colorSeed,
          });
          const y = values.get(model);
          const start =
            isTotal && dates[y.findIndex((value) => value !== null)];
          return {
            x: start ? [shiftDateStringByDays(start, -7), ...dates] : dates,
            y: start ? [0, ...y] : y,
            connectgaps: isTotal,
            name: model,
            type: "scatter",
            mode: "lines+markers",
            line: { color, width: 2, dash: dashed ? "dash" : "solid" },
            marker: {
              color,
              size: 7,
              symbol: (start ? [false, ...isPartial] : isPartial).map(
                (partial) => `${marker || "circle"}${partial ? "-open" : ""}`,
              ),
            },
            customdata: counts,
            hovertemplate: `<b>${model}</b><br>%{x|%b %-d, %Y}: ${isRank ? "rank %{y} of %{customdata}" : `%{y:${isTotal ? ".4~g" : ".3~g"}}${isPercent ? "%" : ""}`}<extra></extra>`,
          };
        }),
    [
      selectedModels,
      values,
      counts,
      isPartial,
      isRank,
      isTotal,
      isPercent,
      dates,
      colorSeed,
    ],
  );

  const [range, setRange] = usePersistentXRange(
    `${viewType}:evaluation:${by}:${file.dates[0]}:${options.from}:${options.to}:${options.weeks?.length}`,
  );
  useChartReset(() => setRange(null));
  // A target end date can be weeks after its forecast's, if already reported
  const daysAhead =
    by === "target" ? 7 * Number(options.horizon ?? file.horizons.at(-1)) : 0;
  const getLastDate = (date) =>
    [shiftDateStringByDays(date, daysAhead), dates.at(-1) ?? date].sort()[0];
  const isByWeek = by === "target" && options.weeks;
  const shownRange = range || [
    shiftDateStringByDays(
      isByWeek ? options.weeks[0] : options.from,
      isTotal ? -11 : -4,
    ),
    shiftDateStringByDays(
      isByWeek ? options.weeks.at(-1) : getLastDate(options.to),
      4,
    ),
  ];
  // Explains the hollow markers, in the downloaded image too
  const partialKey = {
    x: [null],
    y: [null],
    name: "Hollow: not all horizons scored",
    type: "scatter",
    mode: "markers",
    marker: {
      color: getChartInk(colorScheme).soft,
      size: 7,
      symbol: "circle-open",
    },
    hoverinfo: "skip",
  };

  const prefix = { total: "Cumulative ", average: "Season average " }[soFar];
  const yTitle =
    totalLabel && isTotal
      ? totalLabel
      : [
          isRank && "Rank by ",
          prefix,
          label,
          isRatio && ` (1 = ${file.baseline})`,
          relative && isTotal && ` (${file.baseline}: +1 per date)`,
        ]
          .filter(Boolean)
          .join("");

  const base = getBaseChartLayout(colorScheme);
  const ink = getChartInk(colorScheme);
  const layout = {
    ...base,
    showlegend: showLegend,
    hovermode: "closest",
    dragmode: false,
    margin: { l: 64, r: 30, t: 36, b: 30 },
    xaxis: {
      ...base.xaxis,
      type: "date",
      range: copyRange(shownRange),
      rangeselector: getRangeSelector(colorScheme),
      rangeslider: {
        ...RANGESLIDER_STYLE,
        range: [
          shiftDateStringByDays(file.dates[0], isTotal ? -11 : -4),
          shiftDateStringByDays(getLastDate(file.dates.at(-1)), 4),
        ],
      },
    },
    yaxis: {
      ...base.yaxis,
      title: {
        text: yTitle,
      },
      range: getYRange(
        traces,
        shownRange,
        isRatio,
        isRank,
        isPercent && (nominal ?? 100),
      ),
      ...(isPercent && {
        tickvals: [0, 25, 50, 75, nominal ?? 100],
        ticktext: [0, 25, 50, 75, nominal ?? 100].map((tick) => `${tick}%`),
      }),
      ...(isRank && { tickvals: RANK_TICKS, zeroline: false }),
      ...(isRatio && {
        type: "log",
        tickvals: RATIO_TICKS,
        ticktext: RATIO_TICKS.map(String),
      }),
    },
    shapes: reference
      ? [
          {
            type: "line",
            xref: "paper",
            x0: 0,
            x1: 1,
            y0: reference,
            y1: reference,
            line: { color: ink.soft, width: 1, dash: "dot" },
            layer: "below",
          },
        ]
      : [],
  };

  return (
    <div style={{ width: "100%", height: "min(640px, 60vh)", minHeight: 340 }}>
      <Plot
        useResizeHandler
        style={{ width: "100%", height: "100%" }}
        data={isPartial.includes(true) ? [...traces, partialKey] : traces}
        layout={layout}
        config={PLOT_CONFIG}
        onRelayout={(event) => {
          const next = getRelayoutXRange(event, traces);
          if (next && JSON.stringify(next) !== JSON.stringify(range))
            setRange(next);
        }}
      />
    </div>
  );
};

const HIGHLIGHT_COLOR = "#1971c2";

const formatGroup = (group, by, placeNames) => {
  if (by === "horizon") return `${group} wk`;
  if (by === "place") return placeNames.get(group) || group;
  return new Date(`${group}T00:00:00Z`).toLocaleDateString("en-US", {
    month: "short",
    day: "numeric",
    timeZone: "UTC",
  });
};

// Under to over, in the colors of the WIS breakdown
const BIAS_COLORS = ["#2a78d6", "rgba(128, 128, 128, 0.1)", "#eb7814"];

const formatScore = (metric, value) => {
  if (value === null) return "";
  if (METRICS[metric].isPercent)
    return `${metric === "bias" && Math.round(value) > 0 ? "+" : ""}${Math.round(value) || 0}%`;
  if (METRICS[metric].relative) return value.toFixed(2);
  return value >= 100 ? value.toFixed(0) : value.toPrecision(2);
};

// What colors each score of a heatmap, from best to worst
const getHeat = (metric, scores) => {
  const { relative, isPercent } = METRICS[metric];
  if (metric === "bias") return scores;
  if (isPercent)
    return scores.map((row) => row.map((v) => getDistance(metric, v)));
  const logs = scores.map((row) => row.map((v) => (v ? Math.log(v) : NaN)));
  if (relative) return logs;
  // Errors depend on the column's size more than on the model: compared within it
  const means = logs[0]?.map((_, i) => {
    const column = logs.map((row) => row[i]).filter(Number.isFinite);
    return column.reduce((sum, v) => sum + v, 0) / column.length;
  });
  return logs.map((row) => row.map((v, i) => v - means[i]));
};

// A metric per model (best first) and place, forecast or target date, or horizon
export const ScoreHeatmap = ({
  selection,
  metric,
  by,
  hasValues,
  highlighted,
  models,
  placeNames,
  placeLabels,
}) => {
  const { colorScheme } = useMantineColorScheme();
  const { file } = selection;
  const { groups, values, isPartial } = useMemo(() => {
    const scores = scoreBy(selection, by, metric);
    if (by !== "place" || !placeLabels.size) return scores;
    // In the labels' order: each state, then its places
    const labels = scores.groups.map((group) => placeLabels.get(group));
    const order = labels
      .map((_, i) => i)
      .sort((a, b) => labels[a].localeCompare(labels[b]));
    return {
      groups: order.map((i) => scores.groups[i]),
      isPartial: order.map((i) => scores.isPartial[i]),
      values: new Map(
        [...scores.values].map(([model, row]) => [
          model,
          order.map((i) => row[i]),
        ]),
      ),
    };
  }, [selection, by, metric, placeLabels]);
  const { label, relative, isPercent, nominal } = METRICS[metric];
  const isBias = metric === "bias";
  const names = groups.map((group) => formatGroup(group, by, placeNames));
  const scores = models.map((model) => values.get(model));
  const heat = getHeat(metric, scores);
  const gradient = getGradient(heat.flat());
  const maxBias = Math.max(Math.abs(gradient.min), Math.abs(gradient.max));
  const [min, max] = isBias
    ? [-maxBias, maxBias]
    : [gradient.min, gradient.max];
  const colors = isBias ? BIAS_COLORS : SCORE_COLORS;
  const ranksByGroup = groups.map((_, i) =>
    getRankLabels(
      models.map((model) => getDistance(metric, values.get(model)[i])),
    ),
  );
  // State codes and city slugs are short enough for the axis
  const ticks =
    by === "place"
      ? groups.map((group) => placeLabels.get(group) || group)
      : names.map((name, i) =>
          by !== "horizon" && isPartial[i] ? `${name}*` : name,
        );
  // Between one state's MetroCast places and the next's
  const getState = (label) => label.split(" · ")[0];
  const stateStarts =
    by === "place" && placeLabels.size
      ? ticks.flatMap((label, i) =>
          i && getState(label) !== getState(ticks[i - 1]) ? i : [],
        )
      : [];

  const base = getBaseChartLayout(colorScheme);
  return (
    <>
      {max > min && (
        <Group gap="md">
          <GradientBar
            colors={colors}
            {...(isBias && { labels: ["Underprediction", "Overprediction"] })}
            {...(relative && {
              best: Math.exp(min).toFixed(2),
              worst: Math.exp(max).toFixed(2),
            })}
            {...(isPercent &&
              !isBias && {
                best: `(${min.toFixed(0)} points from ${nominal}%)`,
                worst: `(${max.toFixed(0)} points)`,
              })}
          />
          {(isBias || metric === "mae") && (
            <Text size="xs" c="dimmed">
              {isBias
                ? "Overprediction minus underprediction, as % of the WIS"
                : "Colors compare the models within each column"}
            </Text>
          )}
        </Group>
      )}
      {["date", "target"].includes(by) && isPartial.includes(true) && (
        <Text size="xs" c="dimmed">
          * Not all horizons scored
        </Text>
      )}
      <ScrollArea type="auto">
        <Plot
          useResizeHandler
          style={{
            width: "100%",
            minWidth: 240 + groups.length * (hasValues ? 34 : 15),
            height: 90 + models.length * 20 + (groups.length > 60 ? 60 : 0),
          }}
          data={[
            {
              type: "heatmap",
              x: groups.map((_, i) => i),
              y: models.map((_, i) => i),
              z: heat.map((row) =>
                row.map((v) => (Number.isFinite(v) ? v : null)),
              ),
              text: scores.map((row) => row.map((v) => formatScore(metric, v))),
              customdata: models.map((model, m) =>
                names.map((name, i) => [model, name, ranksByGroup[i][m]]),
              ),
              texttemplate: hasValues ? "%{text}" : undefined,
              hovertemplate: `<b>%{customdata[0]}</b><br>%{customdata[1]}<br>${label}: %{text}<br>Rank: %{customdata[2]}<extra></extra>`,
              hoverongaps: false,
              zmin: min,
              zmax: max,
              colorscale: colors.map((color, i) => [i / 2, color]),
              xgap: 1,
              ygap: 1,
              showscale: false,
            },
          ]}
          layout={{
            ...base,
            dragmode: false,
            margin: { l: 60, r: 20, t: 40, b: 10 },
            shapes: [
              ...stateStarts.map((i) => ({
                type: "line",
                yref: "paper",
                x0: i - 0.5,
                x1: i - 0.5,
                y0: 0,
                y1: 1,
                line: { color: getChartInk(colorScheme).soft, width: 1 },
              })),
              ...models.flatMap((model, i) =>
                highlighted.includes(model)
                  ? {
                      type: "rect",
                      xref: "paper",
                      x0: 0,
                      x1: 1,
                      y0: i - 0.5,
                      y1: i + 0.5,
                      line: { color: HIGHLIGHT_COLOR, width: 2 },
                    }
                  : [],
              ),
            ],
            xaxis: {
              ...base.xaxis,
              side: "top",
              showline: false,
              showgrid: false,
              ticks: "",
              tickvals: groups.map((_, i) => i),
              ticktext: ticks,
              tickfont: { ...base.xaxis.tickfont, size: 10 },
              fixedrange: true,
            },
            yaxis: {
              ...base.yaxis,
              autorange: "reversed",
              showline: false,
              showgrid: false,
              ticks: "",
              tickvals: models.map((_, i) => i),
              ticktext: models.map((model) => {
                const name =
                  model === file.ensemble ? `<b>${model}</b>` : model;
                return highlighted.includes(model)
                  ? `<span style="color: ${HIGHLIGHT_COLOR}">${name}</span>`
                  : name;
              }),
              tickfont: { ...base.yaxis.tickfont, size: 11 },
              fixedrange: true,
            },
          }}
          config={PLOT_CONFIG}
        />
      </ScrollArea>
    </>
  );
};
