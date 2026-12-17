import { DATASETS } from "../config/datasets";

// Each hub's own ensemble, also the model its pages start with
const OFFICIAL_ENSEMBLES = new Set(
  Object.values(DATASETS)
    .flatMap((dataset) => [dataset.defaultModel, dataset.longTermDefaultModel])
    .filter(Boolean),
);

export const isOfficialEnsemble = (model) => OFFICIAL_ENSEMBLES.has(model);

/** Whether a model combines several others. */
export const isEnsemble = (info) =>
  Boolean(info?.ensemble || info?.hub_ensemble);

/**
 * Whether the hub's ensemble may use a model, for one target or any of them, as
 * its team declared. The hub's ensemble itself isn't "left out".
 * Models without info count as eligible: nothing says otherwise.
 * @param {string} model
 * @param {Object} [info] - The model's entry in metadata.json's model_info
 * @param {string|null} [target]
 */
export const isEnsembleEligible = (model, info, target = null) => {
  if (!info || isOfficialEnsemble(model)) return true;
  if (info.designated === false) return false;
  return (
    !target ||
    !info.designated_targets ||
    info.designated_targets.includes(target)
  );
};

/** Whether a model passes the model filters (components/ModelFilters.jsx). */
export const isModelListed = (model, info, target, { kind, hub }) =>
  (kind === "all" ||
    (kind === "noHub"
      ? !info?.hub_ensemble
      : isEnsemble(info) === (kind === "ensembles"))) &&
  (hub === "all" || isEnsembleEligible(model, info, target) === (hub === "in"));
