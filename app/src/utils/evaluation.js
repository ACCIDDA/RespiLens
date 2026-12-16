/**
 * Averages the per-forecast scores of one evaluation file (see
 * scripts/evaluation_scores.py) per model, over any dates, horizons and places.
 */

// The scores that can be charted. `scores`: the file's list they come from;
// `ratio`: the key of their ratio to the baseline's, which colors them
export const METRICS = {
  logRelativeWis: {
    label: "Rel. log WIS",
    scores: "log_wis",
    relative: true,
    ratio: "logRelativeWis",
  },
  logWis: {
    label: "Log WIS",
    scores: "log_wis",
    relative: false,
    ratio: "logWisToBaseline",
  },
  relativeWis: {
    label: "Rel. WIS",
    scores: "wis",
    relative: true,
    ratio: "relativeWis",
  },
  wis: { label: "WIS", scores: "wis", relative: false, ratio: "wisToBaseline" },
};

// How good a score is, from 1 (good) through 0 (neutral) to -1 (bad)
export const clamp = (value) => Math.max(-1, Math.min(1, value));
// A third of the baseline's error is fully good, triple is fully bad
export const versusBaseline = (ratio) => clamp(-Math.log(ratio) / Math.log(3));
// Green for good, magenta for bad: distinct with red-green color blindness
export const tint = (goodness) => {
  if (!Number.isFinite(goodness)) return undefined;
  const color = goodness > 0 ? "47, 158, 68" : "192, 38, 168";
  return `rgba(${color}, ${(Math.abs(goodness) * 0.45).toFixed(3)})`;
};

// Only admissions are also scored on the log scale
export const getTargetMetrics = (target) =>
  Object.keys(METRICS).filter(
    (key) => METRICS[key].scores !== "log_wis" || /hosp/.test(target),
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

// The forecasts that can be scored: those at least one model made
const getCells = (file, { from, to, only, horizon, location }) => {
  const { models, dates, horizons, locations, wis } = file;
  const size = getSize(file);
  const cells = [];
  dates.forEach((date, d) => {
    if (date < from || date > to || (only && !only.includes(date))) return;
    horizons.forEach((h, i) => {
      if (horizon !== null && String(h) !== horizon) return;
      locations.forEach((place, l) => {
        if (location ? place !== location : place === "US") return;
        const cell = (d * horizons.length + i) * locations.length + l;
        if (models.some((_, m) => wis[m * size + cell] !== null))
          cells.push(cell);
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
 * @param {string|null} options.horizon - One horizon, or null for all
 * @param {string|null} options.location - One location, or null for every jurisdiction (not the US)
 * @param {number} options.minSubmitted - Leave out models with a lower % of forecasts submitted
 */
export const selectForecasts = (file, options) => {
  const size = getSize(file);
  const { models, wis } = file;
  const offsets = models.map((_, m) => m * size);
  const cells = getCells(file, options);
  const submitted = offsets.map((offset) =>
    cells.reduce((n, cell) => n + (wis[offset + cell] !== null ? 1 : 0), 0),
  );
  const active = models.map((_, m) => m).filter((m) => submitted[m] > 0);
  const included = active.filter(
    (m) => (100 * submitted[m]) / cells.length >= options.minSubmitted,
  );
  // The baseline is what the others are relative to, even when left out
  const baseline = models.indexOf(file.baseline);
  const compared =
    included.includes(baseline) || !submitted[baseline]
      ? included
      : [...included, baseline];
  return {
    file,
    options,
    cells,
    // The same over the whole season, for charts that show more than the dates picked
    getSeasonCells: () =>
      getCells(file, {
        ...options,
        from: file.dates[0],
        to: file.dates.at(-1),
      }),
    total: cells.length,
    modelCount: active.length,
    submitted,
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
  const { file, cells, total, submitted, offsets, included, baseline } =
    selection;
  const relativeWis = getRelative(selection, "wis", cells);
  const logRelativeWis = getRelative(selection, "log_wis", cells);

  return included.map((m, index) => {
    const sums = { wis: 0, log_wis: 0, ae: 0 };
    // On the forecasts the baseline made too: this model's scores, and its
    const own = { wis: 0, log_wis: 0, ae: 0 };
    const reference = { wis: 0, log_wis: 0, ae: 0 };
    let count = 0;
    let over = 0;
    let under = 0;
    let in50 = 0;
    let in95 = 0;
    for (const cell of cells) {
      const at = offsets[m] + cell;
      if (file.wis[at] === null) continue;
      const baselineAt = offsets[baseline] + cell;
      const isShared = baseline >= 0 && file.wis[baselineAt] !== null;
      count += 1;
      for (const key of Object.keys(sums)) {
        if (!file[key]) continue;
        sums[key] += file[key][at];
        if (isShared) {
          own[key] += file[key][at];
          reference[key] += file[key][baselineAt];
        }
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
      wisToBaseline: own.wis / reference.wis,
      logWisToBaseline: own.log_wis / reference.log_wis,
      maeToBaseline: own.ae / reference.ae,
      coverage50: (100 * in50) / count,
      coverage95: (100 * in95) / count,
      submitted: submitted[m],
      submittedPercent: (100 * submitted[m]) / total,
    };
  });
};

/**
 * One metric per included model and forecast date, horizon or place.
 * @param {Object} selection - From selectForecasts
 * @param {"date"|"horizon"|"place"} by
 * @param {string} metric - Key of METRICS
 * @param {boolean} [wholeSeason] - Every date of the season, not only those picked
 * @returns {{groups: string[], values: Map<string, (number|null)[]>}} values per model, in groups' order
 */
export const scoreBy = (selection, by, metric, wholeSeason = false) => {
  const { file, offsets, included } = selection;
  const { scores: key, relative } = METRICS[metric];
  const places = file.locations.length;
  const getGroup = {
    date: (cell) =>
      file.dates[Math.floor(cell / places / file.horizons.length)],
    horizon: (cell) =>
      String(file.horizons[Math.floor(cell / places) % file.horizons.length]),
    place: (cell) => file.locations[cell % places],
  }[by];

  const cellsByGroup = new Map();
  const cells = wholeSeason ? selection.getSeasonCells() : selection.cells;
  for (const cell of cells) {
    const group = getGroup(cell);
    if (!cellsByGroup.has(group)) cellsByGroup.set(group, []);
    cellsByGroup.get(group).push(cell);
  }
  const groups = [...cellsByGroup.keys()].sort();
  const values = new Map(included.map((m) => [file.models[m], []]));
  for (const group of groups) {
    const groupCells = cellsByGroup.get(group);
    const relativeValues = relative
      ? getRelative(selection, key, groupCells)
      : null;
    included.forEach((m, index) => {
      let sum = 0;
      let count = 0;
      for (const cell of groupCells) {
        const value = file[key][offsets[m] + cell];
        if (value === null) continue;
        sum += value;
        count += 1;
      }
      const value = relative ? relativeValues[index] : sum / count;
      values
        .get(file.models[m])
        .push(count && Number.isFinite(value) ? value : null);
    });
  }
  return { groups, values };
};
