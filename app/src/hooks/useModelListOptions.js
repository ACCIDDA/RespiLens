import { useMemo } from "react";
import { useSessionStorage } from "@mantine/hooks";
import { DEFAULT_MIN_SUBMITTED } from "../utils/evaluation";
import { useEvaluation } from "./useEvaluation";

// The options kept in the evaluation's address, and their values
const IN_ADDRESS = {
  kind: ["all", "ensembles", "single", "noHub"],
  hub: ["all", "in", "out"],
};

/**
 * How the lists of models are filtered and sorted: [options, setOption].
 * Kept for the browser session; in the evaluation, the filters are in the
 * address instead (eval_kind, eval_hub), so links keep them.
 */
export const useModelListOptions = () => {
  const { isEvaluation, getSetting, updateSettings } = useEvaluation();
  const [stored, setStored] = useSessionStorage({
    key: "respilens-model-list",
    defaultValue: {
      kind: "all",
      hub: "all",
      metric: "",
      period: "season",
      minSubmitted: String(DEFAULT_MIN_SUBMITTED),
    },
    getInitialValueInEffect: false,
  });

  const read = (key) => {
    if (!isEvaluation) return stored[key];
    const value = getSetting(key);
    return IN_ADDRESS[key].includes(value) ? value : "all";
  };
  const kind = read("kind");
  const hub = read("hub");
  const options = useMemo(
    () => ({ ...stored, kind, hub }),
    [stored, kind, hub],
  );

  const setOption = (key, value) =>
    isEvaluation && IN_ADDRESS[key]
      ? updateSettings({ [key]: value === "all" ? null : value })
      : setStored((current) => ({ ...current, [key]: value }));
  return [options, setOption];
};
