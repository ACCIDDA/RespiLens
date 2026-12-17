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
  scoreBy,
} from "../utils/evaluation";
import { copyRange, getRelayoutXRange } from "../utils/plotRange";

const RATIO_TICKS = [0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5, 10];

const getYRange = (traces, [start, end], isRatio) => {
  const values = traces.flatMap(({ x, y }) =>
    y.filter(
      (value, i) => value !== null && x[i] >= start && x[i].slice(0, 10) <= end,
    ),
  );
  if (!values.length) return undefined;
  // Room at the top for the legend
  const max = Math.max(...values);
  if (!isRatio) return [0, max * 1.2];
  const low = Math.log10(Math.min(...values, 0.9));
  const high = Math.log10(Math.max(max, 1.1));
  return [low - 0.04, high + 0.2 * (high - low)];
};

// A metric for each forecast date of the season, one line per model: like the
// forecast charts, with the dates picked as the first window. Cumulative: over
// all forecasts from the first date picked
export const ScoresOverTime = ({
  selection,
  metric,
  cumulative,
  selectedModels,
}) => {
  const { colorScheme } = useMantineColorScheme();
  const { colorSeed, showLegend, viewType } = useView();
  const { file, options } = selection;
  const { relative: isRatio, label } = METRICS[metric];

  const { groups: dates, values } = useMemo(
    () => scoreBy(selection, "date", metric, { wholeSeason: true, cumulative }),
    [selection, metric, cumulative],
  );
  const traces = useMemo(
    () =>
      selectedModels
        .filter((model) => values.has(model))
        .map((model) => {
          const { color, dashed } = getModelStyle(model, {
            shownModels: selectedModels,
            colorSeed,
          });
          return {
            x: dates,
            y: values.get(model),
            name: model,
            type: "scatter",
            mode: "lines+markers",
            line: { color, width: 2, dash: dashed ? "dash" : "solid" },
            marker: { color, size: 6 },
            hovertemplate: `<b>${model}</b><br>%{x|%b %-d, %Y}: %{y:.3~g}<extra></extra>`,
          };
        }),
    [selectedModels, values, dates, colorSeed],
  );

  const [range, setRange] = usePersistentXRange(
    `${viewType}:evaluation:${file.dates[0]}:${options.from}:${options.to}`,
  );
  useChartReset(() => setRange(null));
  const shownRange = range || [
    shiftDateStringByDays(options.from, -4),
    shiftDateStringByDays(options.to, 4),
  ];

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
          shiftDateStringByDays(file.dates[0], -4),
          shiftDateStringByDays(file.dates.at(-1), 4),
        ],
      },
    },
    yaxis: {
      ...base.yaxis,
      title: {
        text: `${cumulative ? "Cumulative " : ""}${label}${isRatio ? ` (1 = ${file.baseline})` : ""}`,
      },
      range: getYRange(traces, shownRange, isRatio),
      ...(isRatio && {
        type: "log",
        tickvals: RATIO_TICKS,
        ticktext: RATIO_TICKS.map(String),
      }),
    },
    shapes: isRatio
      ? [
          {
            type: "line",
            xref: "paper",
            x0: 0,
            x1: 1,
            y0: 1,
            y1: 1,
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

const MAX_WITH_NUMBERS = 12;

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
export const ScoreHeatmap = ({ selection, metric, by, models, placeNames }) => {
  const { colorScheme } = useMantineColorScheme();
  const { file } = selection;
  const { groups, values } = useMemo(
    () => scoreBy(selection, by, metric),
    [selection, by, metric],
  );
  // The baseline is 1 everywhere
  const rows = models.filter((model) => model !== file.baseline);
  const names = groups.map((group) => formatGroup(group, by, placeNames));
  const ratios = rows.map((model) => values.get(model));
  const { min, max } = getGradient(
    ratios.flat().map((ratio) => (ratio ? Math.log(ratio) : NaN)),
  );
  const hasNumbers = groups.length <= MAX_WITH_NUMBERS;
  // State codes and city slugs are short enough for the axis
  const ticks = by === "place" ? groups : names;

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
            minWidth: 240 + groups.length * (hasNumbers ? 42 : 15),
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
              customdata: rows.map((model) =>
                names.map((name) => [model, name]),
              ),
              texttemplate: hasNumbers ? "%{text}" : undefined,
              hovertemplate: `<b>%{customdata[0]}</b><br>%{customdata[1]}<br>${METRICS[metric].label}: %{text}<extra></extra>`,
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
              ticktext: rows.map((model) =>
                model === file.ensemble ? `<b>${model}</b>` : model,
              ),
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
