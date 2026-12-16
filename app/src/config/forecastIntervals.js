export const DEFAULT_INTERVAL_DEFINITIONS = [
  {
    key: "ci50",
    label: "50% interval",
    lowerQuantile: 0.25,
    upperQuantile: 0.75,
  },
  {
    key: "ci80",
    label: "80% interval",
    lowerQuantile: 0.1,
    upperQuantile: 0.9,
  },
  {
    key: "ci95",
    label: "95% interval",
    lowerQuantile: 0.025,
    upperQuantile: 0.975,
  },
];

export const INTERVAL_OPTIONS = [
  { value: "median", label: "Median" },
  ...DEFAULT_INTERVAL_DEFINITIONS.map(({ key, label }) => ({
    value: key,
    label,
  })),
];
export const INTERVAL_KEYS = INTERVAL_OPTIONS.map(({ value }) => value);
