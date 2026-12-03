// Forecasts from open hub pull requests that passed the hub's validation but
// aren't merged yet. The build writes them apart, to <dataset>/pending/, each
// forecast with `pending: { pr, url }`; here they're laid over the merged data.

import { getDataPath } from "./paths";

const SECTIONS = ["forecasts", "peaks"];

// A location's pending file, or null: missing (no open PR reached it, or a
// build without them) or unreadable is never an error
export const fetchPendingForecasts = async (path) => {
  try {
    const response = await fetch(getDataPath(path));
    if (!response.ok) return null;
    const pending = await response.json();
    return pending?.forecasts || pending?.peaks ? pending : null;
  } catch {
    return null;
  }
};

// A PR's forecast replaces the merged one for the same date, target and model
// (a resubmission shows what the team sent last).
export const mergePendingForecasts = (data, pending) => {
  if (!data || !pending) return data;
  const merged = { ...data };
  SECTIONS.forEach((section) => {
    const pendingSection = pending[section];
    if (!pendingSection) return;
    const result = { ...(data[section] || {}) };
    Object.entries(pendingSection).forEach(([date, targets]) => {
      const dateEntry = { ...(result[date] || {}) };
      Object.entries(targets).forEach(([target, models]) => {
        dateEntry[target] = { ...(dateEntry[target] || {}), ...models };
      });
      result[date] = dateEntry;
    });
    merged[section] = result;
  });

  // Merged sample paths belong to the forecast a PR replaces
  const trajectories = data.sample_trajectories;
  if (trajectories && pending.forecasts) {
    const kept = { ...trajectories };
    Object.entries(pending.forecasts).forEach(([date, targets]) => {
      if (!kept[date]) return;
      kept[date] = { ...kept[date] };
      Object.entries(targets).forEach(([target, models]) => {
        if (!kept[date][target]) return;
        kept[date][target] = { ...kept[date][target] };
        Object.keys(models).forEach(
          (model) => delete kept[date][target][model],
        );
      });
    });
    merged.sample_trajectories = kept;
  }
  return merged;
};

// Model -> { pr, url } for models whose forecast on one of these dates (for
// this target, or any target when none is given) comes from an open PR
export const getPendingModels = (section, dates = [], target = null) => {
  const pendingModels = new Map();
  if (!section) return pendingModels;
  dates.forEach((date) => {
    const targets = section[date] || {};
    const entries = target ? [targets[target] || {}] : Object.values(targets);
    entries.forEach((models) => {
      Object.entries(models).forEach(([model, forecast]) => {
        if (forecast?.pending && !pendingModels.has(model)) {
          pendingModels.set(model, forecast.pending);
        }
      });
    });
  });
  return pendingModels;
};

// The latest date with at least one merged forecast: the default, so a page
// doesn't open on a date only open PRs have reached
export const getLatestMergedDate = (dates, section) => {
  for (let i = dates.length - 1; i >= 0; i -= 1) {
    const targets = section?.[dates[i]];
    if (
      !targets ||
      Object.values(targets).some((models) =>
        Object.values(models).some((forecast) => !forecast?.pending),
      )
    ) {
      return dates[i];
    }
  }
  return dates[dates.length - 1];
};

// One line for a chart's hover. A PR merged after the site's last full
// update stays shown until that update has it.
export const describePending = (pending) =>
  pending.merged
    ? `PR #${pending.pr}, merged since the last full update`
    : `Open PR #${pending.pr}, not merged yet`;

export const PENDING_NOTE =
  "From an open pull request to the hub: it passed the hub's validation but isn't merged yet.";
