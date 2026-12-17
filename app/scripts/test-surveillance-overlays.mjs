import assert from "node:assert/strict";
import test from "node:test";
import { nhsnTargetsToColumnsMap } from "../src/utils/mapUtils.js";
import {
  divideByMean,
  FLU_PEAK_OBSERVED_TARGET,
  OVERLAY_VIEWS,
  getSeriesUnit,
  forecastYRange,
  getSurveillanceOptions,
  groupSurveillanceMeasures,
  makeSurveillanceTrace,
  parseOverlayId,
  resolveOverlayId,
} from "../src/utils/surveillanceOverlays.js";

const dates = ["2026-11-14"];
const column = "Total Influenza Admissions";
const sources = [
  {
    location: "US",
    geography: "United States",
    source: "NHSN",
    series: { dates, [column]: [900] },
  },
  {
    location: "SC",
    geography: "South Carolina",
    source: "NHSN",
    series: { dates, [column]: [20] },
  },
];

test("the same measure in two places plots independently and survives sharing", () => {
  const options = getSurveillanceOptions(sources, "count", {});
  const traces = options.map((option) =>
    makeSurveillanceTrace(option, "count", "blue"),
  );
  assert.notEqual(traces[0].legendgroup, traces[1].legendgroup);
  assert.deepEqual(
    traces.map((t) => t.y),
    [[900], [20]],
  );
  assert.match(traces[1].name, /South Carolina/);
  const params = new URLSearchParams(
    options.map((o) => ["surveillance", o.id]),
  );
  const ids = new URLSearchParams(params.toString()).getAll("surveillance");
  assert.deepEqual(
    ids.map((id) => parseOverlayId(resolveOverlayId(id, "NC")).location),
    ["US", "SC"],
  );
  assert.equal(resolveOverlayId("NHSN:" + column, "SC"), options[1].id);
});

test("All pathogens includes hospital capacity and excludes individual pathogens", () => {
  const series = {
    dates,
    [column]: [2],
    "Total RSV Admissions": [1],
    "Total COVID-19 Admissions": [2],
    "Number of Inpatient Beds": [200],
    "Total Confirmed New Respiratory Admissions (COVID-19, Influenza, and RSV)":
      [3],
  };
  const options = getSurveillanceOptions(
    [{ ...sources[0], series }],
    "count",
    {},
  );
  assert.deepEqual(
    options.filter((o) => o.pathogen === "combined").map((o) => o.label),
    [
      "Number of Inpatient Beds",
      "Total Confirmed New Respiratory Admissions (COVID-19, Influenza, and RSV)",
    ],
  );
});

test("overlays exclude cumulative measures and retain weekly totals", () => {
  const series = {
    dates,
    [column]: [2],
    "Cumulative Seasonal Total Confirmed New Influenza Admissions": [10],
    "Cumulative Seasonal Total Confirmed New Respiratory Admissions (COVID-19, Influenza, and RSV)":
      [30],
  };
  const options = getSurveillanceOptions(
    [{ ...sources[0], series }],
    "count",
    {},
  );
  assert.deepEqual(
    options.map((option) => option.label),
    [column],
  );
});

test("HSA percentages only appear on compatible axes", () => {
  const area = {
    source: "NSSP",
    location: "SC_160",
    geography: "South Carolina · HSA 160",
    series: { dates, percent_visits_influenza: [4] },
  };
  assert.deepEqual(getSurveillanceOptions([area], "count", {}), []);
  const [option] = getSurveillanceOptions([area], "proportion", {
    percent_visits_influenza: "Influenza",
  });
  assert.equal(parseOverlayId(option.id).location, "SC_160");
  assert.equal(option.pathogen, "flu");
  assert.deepEqual(
    makeSurveillanceTrace(option, "proportion", "blue").y,
    [0.04],
  );
  assert.equal(parseOverlayId("../SC|NSSP:percent_visits_influenza"), null);
});

test("group admissions by age and separate hospital and ICU patients", () => {
  const labels = [
    "Number of Influenza Admissions, unknown age",
    "Number of Adult Influenza Admissions, 18-49 years",
    "Number of Pediatric Influenza Admissions, 5-17 years",
    "Total Adult Influenza Admissions",
    "Total Influenza Admissions",
    "Total ICU Patients Hospitalized with Influenza",
    "Total Patients Hospitalized with Influenza",
  ];
  const options = labels.map((label) => ({ label, pathogen: "flu" }));
  const groups = groupSurveillanceMeasures(options, "flu");
  assert.deepEqual(
    groups.map((g) => g.title),
    [
      "Hospital admissions",
      "Admissions by age",
      "Hospitalized patients",
      "ICU patients",
    ],
  );
  assert.deepEqual(groups[0].items, [options[4], options[3]]);
  assert.deepEqual(groups[1].items, [options[2], options[1], options[0]]);
  assert.deepEqual(groupSurveillanceMeasures(options, "flu", "by age"), [
    groups[1],
  ]);
});

test("bed occupancy, capacity and ICU patients remain distinct", () => {
  const options = [
    "Number of ICU Beds Occupied",
    "Number of ICU Beds",
    "Number of Inpatient Beds",
    "Number of Inpatient Beds Occupied",
  ].map((label) => ({ label, pathogen: "combined" }));
  assert.deepEqual(
    groupSurveillanceMeasures(options, "combined").map((g) => g.title),
    [
      "Inpatient bed capacity",
      "Inpatient bed occupancy",
      "ICU bed capacity",
      "ICU bed occupancy",
    ],
  );
});

test("mean mode includes every NHSN view measure and groups reporting by pathogen", () => {
  const columns = Object.values(nhsnTargetsToColumnsMap).flat();
  const series = {
    dates,
    ...Object.fromEntries(columns.map((name) => [name, [1]])),
  };
  const options = getSurveillanceOptions(
    [{ ...sources[0], series }],
    "mean",
    {},
  );
  assert.deepEqual(
    new Set(options.map((o) => o.seriesId)),
    new Set(columns.map((name) => "NHSN:" + name)),
  );
  for (const [pathogen, label] of [
    ["combined", "Number Hospitals Reporting Number of Inpatient Beds"],
    ["flu", "Percent Hospitals Reporting Influenza Admissions"],
    ["covid", "Number Hospitals Reporting COVID-19 Admissions"],
    ["rsv", "Percent Hospitals Reporting RSV Admissions"],
  ]) {
    const groups = groupSurveillanceMeasures(options, pathogen);
    assert.ok(
      groups.some(
        (group) =>
          group.title.startsWith("Hospitals reporting") &&
          group.items.some((item) => item.label === label),
      ),
    );
  }
});

test("means use the common observed window and preserve gaps and hover values", () => {
  const x = ["2026-01-03", "2026-01-10", "2026-01-17", "2026-01-24"];
  const truth = { dates: x, target: [100, 2, 6, null] };
  const trace = {
    x,
    y: [null, 10, 30, 100],
    customdata: ["", "10%", "30%", "100%"],
  };
  const { divisor, overlays } = divideByMean(truth, "target", [
    trace,
    { x, y: [1, 0, 0, 2] },
  ]);
  assert.equal(divisor, 4);
  assert.deepEqual(overlays[0].y, [null, 0.5, 1.5, 5]);
  assert.deepEqual(overlays[1].y, [1, 0, 0, 2]);
  assert.deepEqual(overlays[0].customdata, trace.customdata);
  assert.equal(trace.y[1], 10);
});

test("disjoint series fall back to their individual full means", () => {
  const { divisor, overlays } = divideByMean(
    { dates, target: [12] },
    "target",
    [{ x: ["2025-01-04", "2025-01-11"], y: [1, 3] }],
  );
  assert.equal(divisor, 12);
  assert.deepEqual(overlays[0].y, [0.5, 1.5]);
});

test("shared dates label the axis and fit history without clipping future forecasts", () => {
  const dates = ["2026-01-03", "2026-01-10", "2026-01-17", "2026-01-24"];
  const observed = { x: dates, y: [75, 1, 1, null] };
  const { commonWindow, meanTitle, overlays } = divideByMean(
    { dates, target: observed.y },
    "target",
    [{ x: dates, y: [null, 1, 3, 100] }],
  );
  assert.deepEqual(commonWindow, dates.slice(1, 3));
  assert.equal(meanTitle, "Value ÷ mean over 2026-01-10 – 2026-01-17");
  const forecast = { x: [dates[3]], y: [5] };
  const fit = (range) =>
    forecastYRange(
      [observed, ...overlays, forecast],
      range,
      0,
      commonWindow,
      observed,
      overlays,
    );
  assert.deepEqual(fit([dates[0], dates[3]]), [0, 5]);
  assert.deepEqual(fit([dates[0], dates[2]]), [0, 1.5]);
  assert.deepEqual(fit([dates[3], dates[3]]), [5, 50]);
});

test("Flu Peak uses weekly observations and keeps future peak intervals in range", () => {
  assert.ok(OVERLAY_VIEWS.has("flu_peak"));
  assert.equal(getSeriesUnit(FLU_PEAK_OBSERVED_TARGET), "count");
  const x = ["2026-11-07", "2026-11-14"];
  const { divisor, overlays, commonWindow } = divideByMean(
    { dates: x, "wk inc flu hosp": [10, 30] },
    FLU_PEAK_OBSERVED_TARGET,
    [{ x, y: [2, 6] }],
  );
  assert.equal(divisor, 20);
  const observed = { x, y: [0.5, 1.5] };
  const size = {
    x: ["2027-01-09", "2027-01-09"],
    y: [40 / divisor, 160 / divisor],
  };
  const timing = { x: ["2026-12-19", "2027-02-06"], y: [4, 4] };
  assert.deepEqual(
    forecastYRange(
      [observed, ...overlays, size, timing],
      ["2026-08-01", "2027-06-30"],
      0,
      commonWindow,
      observed,
      overlays,
    ),
    [0, 8],
  );
});
