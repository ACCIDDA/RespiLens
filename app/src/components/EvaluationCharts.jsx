import { useMemo } from "react";
import { ScrollArea, useMantineColorScheme } from "@mantine/core";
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
  getGradient,
  getRankLabels,
  getRanks,
  scoreBy,
} from "../utils/evaluation";
import { copyRange, getRelayoutXRange } from "../utils/plotRange";

const RATIO_TICKS = [0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5, 10];

const RANK_TICKS = [1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100];

const getYRange = (traces, [start, end], isRatio, isRank, nominal) => {
  const values = traces.flatMap(({ x, y }) =>
    y.filter(
      (value, i) => value !== null && x[i] >= start && x[i].slice(0, 10) <= end,
    ),
  );
  if (!values.length) return undefined;
  // Room at the top for the legend
  const max = Math.max(...values, nominal || 0);
  // The first rank is at the top
  if (isRank) return [max + 0.5, 1 - 0.2 * Math.max(max, 5)];
  if (!isRatio) return [0, max * 1.2];
  const low = Math.log10(Math.min(...values, 0.9));
  const high = Math.log10(Math.max(max, 1.1));
  return [low - 0.04, high + 0.2 * (high - low)];
};

// A metric for each forecast date of the season, one line per model: like the
// forecast charts, with the dates picked as the first window. `soFar`: "total"
// or "average" from the first date picked; totals start at zero a week before a
// model's first forecast
export const ScoresOverTime = ({
  selection,
  metric,
  soFar,
  isRank: isRankPicked,
  selectedModels,
}) => {
  const { colorScheme } = useMantineColorScheme();
  const { colorSeed, showLegend, viewType } = useView();
  const { file, options } = selection;
  const { label, relative, nominal } = METRICS[metric];
  const isTotal = soFar === "total";
  // Totals depend on when a model started, so they aren't ranked
  const isRank = isRankPicked && !isTotal;
  const isRatio = relative && !isRank && !isTotal;
  const isPercent = nominal && !isRank && !isTotal;
  const reference = isRatio ? 1 : isPercent ? nominal : null;

  const { groups: dates, values: scores } = useMemo(
    () => scoreBy(selection, "date", metric, { wholeSeason: true, soFar }),
    [selection, metric, soFar],
  );
  // Among every model scored for that date, plotted or not
  const { values, counts } = useMemo(() => {
    if (!isRank) return { values: scores };
    const models = [...scores.keys()];
    const ranks = dates.map((_, i) =>
      getRanks(
        models.map((model) => {
          const score = scores.get(model)[i];
          return nominal && score !== null ? Math.abs(score - nominal) : score;
        }),
      ),
    );
    return {
      values: new Map(
        models.map((model, m) => [model, ranks.map((rank) => rank[m])]),
      ),
      counts: ranks.map((rank) => rank.filter(Boolean).length),
    };
  }, [isRank, scores, dates, nominal]);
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
            marker: { color, size: 7, symbol: marker },
            customdata: counts,
            hovertemplate: `<b>${model}</b><br>%{x|%b %-d, %Y}: ${isRank ? "rank %{y} of %{customdata}" : `%{y:${isTotal ? ".4~g" : ".3~g"}}${isPercent ? "%" : ""}`}<extra></extra>`,
          };
        }),
    [
      selectedModels,
      values,
      counts,
      isRank,
      isTotal,
      isPercent,
      dates,
      colorSeed,
    ],
  );

  const [range, setRange] = usePersistentXRange(
    `${viewType}:evaluation:${file.dates[0]}:${options.from}:${options.to}`,
  );
  useChartReset(() => setRange(null));
  const shownRange = range || [
    shiftDateStringByDays(options.from, isTotal ? -11 : -4),
    shiftDateStringByDays(options.to, 4),
  ];

  const prefix = { total: "Cumulative ", average: "Season average " }[soFar];
  const yTitle =
    nominal && isTotal
      ? `Cumulative forecasts inside the ${nominal}% interval`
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
          shiftDateStringByDays(file.dates.at(-1), 4),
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
        isPercent && nominal,
      ),
      ...(isPercent && {
        tickvals: [0, 25, 50, 75, 95],
        ticktext: ["0%", "25%", "50%", "75%", "95%"],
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
        data={traces}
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

// A relative metric per model (best first) and place, forecast date or horizon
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
  const { groups, values } = useMemo(() => {
    const scores = scoreBy(selection, by, metric);
    if (by !== "place" || !placeLabels.size) return scores;
    // In the labels' order: each state, then its places
    const labels = scores.groups.map((group) => placeLabels.get(group));
    const order = labels
      .map((_, i) => i)
      .sort((a, b) => labels[a].localeCompare(labels[b]));
    return {
      groups: order.map((i) => scores.groups[i]),
      values: new Map(
        [...scores.values].map(([model, row]) => [
          model,
          order.map((i) => row[i]),
        ]),
      ),
    };
  }, [selection, by, metric, placeLabels]);
  // The baseline is 1 everywhere
  const rows = models.filter((model) => model !== file.baseline);
  const names = groups.map((group) => formatGroup(group, by, placeNames));
  const ratios = rows.map((model) => values.get(model));
  const { min, max } = getGradient(
    ratios.flat().map((ratio) => (ratio ? Math.log(ratio) : NaN)),
  );
  // Among the models listed, the baseline too
  const ranksByGroup = groups.map((_, i) =>
    getRankLabels(models.map((model) => values.get(model)[i] ?? NaN)),
  );
  const ranks = rows.map((model) =>
    ranksByGroup.map((rank) => rank[models.indexOf(model)]),
  );
  // State codes and city slugs are short enough for the axis
  const ticks =
    by === "place"
      ? groups.map((group) => placeLabels.get(group) || group)
      : names;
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
        <GradientBar
          best={Math.exp(min).toFixed(2)}
          worst={Math.exp(max).toFixed(2)}
        />
      )}
      <ScrollArea type="auto">
        <Plot
          useResizeHandler
          style={{
            width: "100%",
            minWidth: 240 + groups.length * (hasValues ? 34 : 15),
            height: 90 + rows.length * 20 + (groups.length > 60 ? 60 : 0),
          }}
          data={[
            {
              type: "heatmap",
              x: groups.map((_, i) => i),
              y: rows.map((_, i) => i),
              z: ratios.map((row) =>
                row.map((ratio) => (ratio ? Math.log(ratio) : null)),
              ),
              text: ratios.map((row) =>
                row.map((ratio) => (ratio ? ratio.toFixed(2) : "")),
              ),
              customdata: rows.map((model, m) =>
                names.map((name, i) => [model, name, ranks[m][i]]),
              ),
              texttemplate: hasValues ? "%{text}" : undefined,
              hovertemplate: `<b>%{customdata[0]}</b><br>%{customdata[1]}<br>${METRICS[metric].label}: %{text}<br>Rank: %{customdata[2]}<extra></extra>`,
              hoverongaps: false,
              zmin: min,
              zmax: max,
              colorscale: SCORE_COLORS.map((color, i) => [i / 2, color]),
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
              ...rows.flatMap((model, i) =>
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
              tickvals: rows.map((_, i) => i),
              ticktext: rows.map((model) => {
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
