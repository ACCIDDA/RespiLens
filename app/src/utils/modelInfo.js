/** Whether a model combines several others. */
export const isEnsemble = (info) =>
  Boolean(info?.ensemble || info?.hub_ensemble);

/**
 * Whether the hub's ensemble may use a model, for one target or any of them.
 * Ensembles built from the hub's own submissions aren't "left out" of it.
 * Models without info count as eligible: nothing says otherwise.
 * @param {Object} [info] - The model's entry in metadata.json's model_info
 * @param {string|null} [target]
 */
export const isEnsembleEligible = (info, target = null) => {
  if (!info || info.hub_ensemble) return true;
  if (info.designated === false) return false;
  return (
    !target ||
    !info.designated_targets ||
    info.designated_targets.includes(target)
  );
};

/** Whether a model passes the model filters (components/ModelFilters.jsx). */
export const isModelListed = (info, target, { kind, hub }) =>
  (kind === "all" ||
    (kind === "noHub"
      ? !info?.hub_ensemble
      : isEnsemble(info) === (kind === "ensembles"))) &&
  (hub === "all" || isEnsembleEligible(info, target) === (hub === "in"));
