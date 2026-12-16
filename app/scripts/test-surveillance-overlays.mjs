import assert from "node:assert/strict";
import test from "node:test";
import {
  getSurveillanceOptions,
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
