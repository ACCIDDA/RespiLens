import { STATE_ABBREVIATION_TO_NAME } from "../../utils/plotLocationDisplay";

// Every state, DC and Puerto Rico, by name. MetroCast covers only some of
// them: its state file is found by name in its metadata.
export const SUMMARY_STATES = Object.fromEntries(
  Object.entries({
    ...STATE_ABBREVIATION_TO_NAME,
    DC: "District of Columbia",
    PR: "Puerto Rico",
  })
    .sort(([, a], [, b]) => a.localeCompare(b))
    .map(([code, name]) => [
      code,
      {
        name,
        flusight: `flusight/${code}_flu.json`,
        covid: `covid19forecasthub/${code}_covid19.json`,
        rsv: `rsvforecasthub/${code}_rsv.json`,
      },
    ]),
);

export const STATE_OPTIONS = Object.entries(SUMMARY_STATES).map(
  ([code, s]) => ({ value: code, label: s.name }),
);
