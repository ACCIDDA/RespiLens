/**
 * Averages the per-forecast scores of one evaluation file (see
 * scripts/evaluation_scores.py) per model, over any dates, horizons and places.
 */

// The scores that can be charted.
// - `scores`: the file's list they come from, and `getValue` how, if not as is
// - `isMain`: also sorts the model lists
// - `inHeatmap`: those comparable between places and dates, or colored within each
// - `isPercent`: the mean in %, of the forecasts or of `getWeight`'s total
// - `nominal`: the best value, when not the lowest
const getCoverage = (bit, nominal) => ({
  label: `${nominal}% coverage`,
  totalLabel: `Cumulative forecasts inside the ${nominal}% interval`,
  scores: "covered",
  getValue: (file, at) => (file.covered[at] & bit ? 1 : 0),
  isPercent: true,
  nominal,
  inHeatmap: true,
});
export const METRICS = {
  logRelativeWis: {
    label: "Rel. log WIS",
    scores: "log_wis",
    relative: true,
    isMain: true,
    inHeatmap: true,
  },
  logWis: { label: "Log WIS", scores: "log_wis", isMain: true },
  relativeWis: {
    label: "Rel. WIS",
    scores: "wis",
    relative: true,
    isMain: true,
    inHeatmap: true,
  },
  wis: { label: "WIS", scores: "wis", isMain: true },
  under: {
    label: "Underprediction",
    scores: "bias",
    getValue: (file, at) => Math.max(-file.bias[at], 0),
  },
  spread: {
    label: "Spread",
    scores: "bias",
    getValue: (file, at) => Math.max(file.wis[at] - Math.abs(file.bias[at]), 0),
  },
  over: {
    label: "Overprediction",
    scores: "bias",
    getValue: (file, at) => Math.max(file.bias[at], 0),
  },
  // Overprediction minus underprediction, as a share of the WIS
  bias: {
    label: "Bias",
    scores: "bias",
    getWeight: (file, at) => file.wis[at],
    isPercent: true,
    nominal: 0,
    inHeatmap: true,
    heatmapOnly: true,
  },
  mae: { label: "MAE", scores: "ae", inHeatmap: true },
  coverage50: getCoverage(1, 50),
  coverage95: getCoverage(2, 95),
  // Of the forecasts at least one model submitted, reported weeks or not
  submitted: {
    label: "Submitted",
    totalLabel: "Cumulative forecasts submitted",
    scores: "wis",
    isSubmission: true,
    isPercent: true,
    highestFirst: true,
  },
};

/** What orders a metric's values: the lowest is the best. */
export const getDistance = (metric, value) => {
  const { nominal, highestFirst } = METRICS[metric];
  if (value === null || value === undefined) return NaN;
  if (highestFirst) return -value;
  return nominal === undefined ? value : Math.abs(value - nominal);
};

// Green for the best score (position 0), magenta for the worst (1), pale between:
// distinct with red-green color blindness
const getColor = (position) =>
  `rgba(${position < 0.5 ? "47, 158, 68" : "192, 38, 168"}, ${0.05 + 1.1 * Math.abs(position - 0.5)})`;
export const SCORE_COLORS = [
  getColor(0),
  "rgba(128, 128, 128, 0.1)",
  getColor(1),
];

/**
 * Colors scores by their place between the lowest and the highest of them.
 * @param {number[]} values - Lower is better
 * @returns {{min: number, max: number, color: (value: number) => string|undefined}}
 */
export const getGradient = (values) => {
  const finite = values.filter(Number.isFinite);
  const min = Math.min(...finite);
  const max = Math.max(...finite);
  return {
    min,
    max,
    color: (value) =>
      Number.isFinite(value)
        ? getColor(max > min ? (value - min) / (max - min) : 0)
        : undefined,
  };
};

/** Ranks, 1 for the lowest value; equal values share one, missing ones have none (null). */
export const getRanks = (values) => {
  const sorted = values.filter(Number.isFinite).sort((a, b) => a - b);
  return values.map((value) =>
    Number.isFinite(value) ? sorted.indexOf(value) + 1 : null,
  );
};

/** Ranks out of how many are ranked: "1/57", or null without one. */
export const getRankLabels = (values) => {
  const ranks = getRanks(values);
  const count = ranks.filter(Boolean).length;
  return ranks.map((rank) => rank && `${rank}/${count}`);
};

// As in CDC's reports: models that submitted less aren't scored by default
export const DEFAULT_MIN_SUBMITTED = 75;

// Only admissions are also scored on the log scale
export const getTargetMetrics = (target) =>
  Object.keys(METRICS).filter(
    (key) =>
      METRICS[key].isMain &&
      (METRICS[key].scores !== "log_wis" || /hosp/.test(target)),
  );

const getSize = ({ dates, horizons, locations }) =>
  dates.length * horizons.length * locations.length;

// A model's geometric mean ratio of scores to every other model, each pair on
// the forecasts both made, then divided by the baseline's
const relativeScores = (scores, models, cells, baselineIndex) => {
  const logMeans = models.map((a) => {
    let sum = 0;
    let pairs = 0;
    for (const b of models) {
      let scoreA = 0;
      let scoreB = 0;
      for (const cell of cells) {
        const valueA = scores[a + cell];
        const valueB = scores[b + cell];
        if (valueA !== null && valueB !== null) {
          scoreA += valueA;
          scoreB += valueB;
        }
      }
      if (scoreA > 0 && scoreB > 0) {
        sum += Math.log(scoreA / scoreB);
        pairs += 1;
      }
    }
    return pairs ? sum / pairs : NaN;
  });
  return logMeans.map((value) => Math.exp(value - logMeans[baselineIndex]));
};

export const addWeeks = (date, weeks) =>
  new Date(Date.parse(date) + weeks * 7 * 86400000).toISOString().slice(0, 10);

/** The weeks with scored forecasts, by target end date. */
export const getTargetWeeks = (file) => {
  const { models, dates, horizons, locations, wis } = file;
  const size = getSize(file);
  const weeks = new Set();
  dates.forEach((date, d) =>
    horizons.forEach((horizon, h) => {
      const week = addWeeks(date, horizon);
      if (weeks.has(week)) return;
      const start = (d * horizons.length + h) * locations.length;
      const isScored = models.some((_, m) =>
        locations.some((_, l) => wis[m * size + start + l] !== null),
      );
      if (isScored) weeks.add(week);
    }),
  );
  return [...weeks].sort();
};

// The forecasts at least one model made: by default, those that can be scored
const getCells = (
  file,
  { from, to, only, weeks, horizon, location, places },
  isMade = (at) => file.wis[at] !== null,
) => {
  const { models, dates, horizons, locations } = file;
  const size = getSize(file);
  const cells = [];
  dates.forEach((date, d) => {
    if (date < from || date > to || (only && !only.includes(date))) return;
    horizons.forEach((h, i) => {
      if (horizon !== null && String(h) !== horizon) return;
      if (weeks && !weeks.includes(addWeeks(date, h))) return;
      locations.forEach((place, l) => {
        if (location ? place !== location : place === "US") return;
        if (!location && places && !places.has(place)) return;
        const cell = (d * horizons.length + i) * locations.length + l;
        if (models.some((_, m) => isMade(m * size + cell))) cells.push(cell);
      });
    });
  });
  return cells;
};

/**
 * Which forecasts and models to compare.
 * @param {Object} file - Evaluation file
 * @param {Object} options
 * @param {string} options.from - First reference date
 * @param {string} options.to - Last reference date
 * @param {string[]} [options.only] - Of those, only these reference dates
 * @param {string[]|null} [options.weeks] - Only forecasts of these weeks (target end dates)
 * @param {string|null} options.horizon - One horizon, or null for all
 * @param {string|null} options.location - One location, or null for every jurisdiction (not the US)
 * @param {Set<string>|null} [options.places] - Without a location, only these
 * @param {number} options.minSubmitted - Leave out models with a lower % of forecasts submitted
 */
export const selectForecasts = (file, options) => {
  const size = getSize(file);
  const { models, wis } = file;
  // Submitted for a week already reported or not
  const unscored = new Set(file.unscored);
  const isSubmitted = (at) => wis[at] !== null || unscored.has(at);
  const offsets = models.map((_, m) => m * size);
  const cells = getCells(file, options);
  const possible = getCells(file, options, isSubmitted);
  const submittedPercent = offsets.map(
    (offset) =>
      (100 * possible.filter((cell) => isSubmitted(offset + cell)).length) /
      possible.length,
  );
  const isScored = (m) => cells.some((cell) => wis[offsets[m] + cell] !== null);
  const active = models.map((_, m) => m).filter(isScored);
  const included = active.filter(
    (m) => submittedPercent[m] >= options.minSubmitted,
  );
  // The baseline is what the others are relative to, even when left out
  const baseline = models.indexOf(file.baseline);
  const compared =
    included.includes(baseline) || !active.includes(baseline)
      ? included
      : [...included, baseline];
  return {
    file,
    options,
    cells,
    // The same over the whole season, for charts that show more than the dates picked
    getSeasonCells: (isMade) =>
      getCells(
        file,
        {
          ...options,
          from: file.dates[0],
          to: file.dates.at(-1),
          weeks: null,
        },
        isMade,
      ),
    isSubmitted,
    total: cells.length,
    modelCount: active.length,
    submittedPercent,
    offsets,
    included,
    compared,
    baseline,
  };
};

const getRelative = ({ file, offsets, compared, baseline }, key, cells) => {
  const baselineIndex = compared.indexOf(baseline);
  return baselineIndex < 0 || !file[key]
    ? []
    : relativeScores(
        file[key],
        compared.map((m) => offsets[m]),
        cells,
        baselineIndex,
      );
};

/** One row of scores per included model. */
export const evaluateModels = (selection) => {
  const { file, cells, submittedPercent, offsets, included } = selection;
  const relativeWis = getRelative(selection, "wis", cells);
  const logRelativeWis = getRelative(selection, "log_wis", cells);

  return included.map((m, index) => {
    const sums = { wis: 0, log_wis: 0, ae: 0 };
    let count = 0;
    let over = 0;
    let under = 0;
    let in50 = 0;
    let in95 = 0;
    for (const cell of cells) {
      const at = offsets[m] + cell;
      if (file.wis[at] === null) continue;
      count += 1;
      for (const key of Object.keys(sums)) {
        if (file[key]) sums[key] += file[key][at];
      }
      over += Math.max(file.bias[at], 0);
      under += Math.max(-file.bias[at], 0);
      in50 += file.covered[at] & 1;
      in95 += file.covered[at] >> 1;
    }
    return {
      model: file.models[m],
      relativeWis: relativeWis[index] ?? NaN,
      logRelativeWis: logRelativeWis[index] ?? NaN,
      wis: sums.wis / count,
      logWis: file.log_wis ? sums.log_wis / count : NaN,
      mae: sums.ae / count,
      // The WIS is the sum of these three
      over: over / count,
      under: under / count,
      spread: (sums.wis - over - under) / count,
      bias: (100 * (over - under)) / sums.wis,
      coverage50: (100 * in50) / count,
      coverage95: (100 * in95) / count,
      submittedPercent: submittedPercent[m],
    };
  });
};

/**
 * One metric per included model and forecast date, target end date, horizon or place.
 * @param {Object} selection - From selectForecasts
 * @param {"date"|"target"|"horizon"|"place"} by
 * @param {string} metric - Key of METRICS
 * @param {Object} [over]
 * @param {boolean} [over.wholeSeason] - Every date of the season, not only those picked
 * @param {"total"|"average"|null} [over.soFar] - By date or target, for the forecasts from the first date picked: the running total of
 *   each date's score (for coverage, and submissions, of the number of forecasts), or the score over all the
 *   forecasts so far, which ends at the table's
 * @returns {{groups: string[], values: Map<string, (number|null)[]>, isPartial: boolean[]}} values per model, in
 *   groups' order, and the groups where some horizons have no forecast to score (yet)
 */
export const scoreBy = (
  selection,
  by,
  metric,
  { wholeSeason = false, soFar = null } = {},
) => {
  const { file, offsets, included } = selection;
  const {
    scores: key,
    relative,
    isPercent,
    isSubmission,
    getWeight = () => 1,
    getValue = isSubmission
      ? (_, at) => (selection.isSubmitted(at) ? 1 : 0)
      : (_, at) => file[key][at],
  } = METRICS[metric];
  const places = file.locations.length;
  const getDate = (cell) =>
    file.dates[Math.floor(cell / places / file.horizons.length)];
  const getHorizon = (cell) =>
    file.horizons[Math.floor(cell / places) % file.horizons.length];
  const targetDates = file.dates.map((date) =>
    file.horizons.map((horizon) => addWeeks(date, horizon)),
  );
  const getTargetDate = (cell) => {
    const index = Math.floor(cell / places);
    const horizons = file.horizons.length;
    return targetDates[Math.floor(index / horizons)][index % horizons];
  };
  const getGroup = {
    date: getDate,
    target: getTargetDate,
    horizon: (cell) => String(getHorizon(cell)),
    place: (cell) => file.locations[cell % places],
  }[by];

  const { from, weeks, horizon } = selection.options;
  const cellsByGroup = new Map();
  const cells = wholeSeason
    ? selection.getSeasonCells(isSubmission ? selection.isSubmitted : undefined)
    : selection.cells;
  for (const cell of cells) {
    if (
      soFar &&
      (weeks ? getTargetDate(cell) < weeks[0] : getDate(cell) < from)
    )
      continue;
    const group = getGroup(cell);
    if (!cellsByGroup.has(group)) cellsByGroup.set(group, []);
    cellsByGroup.get(group).push(cell);
  }
  const groups = [...cellsByGroup.keys()].sort(
    by === "horizon" ? (a, b) => a - b : undefined,
  );
  const isPartial = groups.map(
    (group) =>
      new Set(cellsByGroup.get(group).map(getHorizon)).size <
      (horizon === null ? file.horizons.length : 1),
  );
  if (soFar === "average")
    groups.reduce((before, group) => {
      const upTo = before.concat(cellsByGroup.get(group));
      cellsByGroup.set(group, upTo);
      return upTo;
    }, []);
  const values = new Map(included.map((m) => [file.models[m], []]));
  for (const group of groups) {
    const groupCells = cellsByGroup.get(group);
    const relativeValues = relative
      ? getRelative(selection, key, groupCells)
      : null;
    included.forEach((m, index) => {
      let sum = 0;
      let count = 0;
      let weight = 0;
      for (const cell of groupCells) {
        const at = offsets[m] + cell;
        if (file[key][at] === null && !isSubmission) continue;
        sum += getValue(file, at);
        weight += getWeight(file, at);
        count += 1;
      }
      let value = relative ? relativeValues[index] : sum / weight;
      if (isPercent) value = soFar === "total" ? sum : 100 * value;
      values
        .get(file.models[m])
        .push(count && Number.isFinite(value) ? value : null);
    });
  }
  if (soFar === "total")
    values.forEach((row) => {
      let total = 0;
      // A date without forecasts stays empty
      row.forEach((value, i) => {
        if (value !== null) row[i] = total += value;
      });
    });
  return { groups, values, isPartial };
};
