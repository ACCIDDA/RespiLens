import { useSessionStorage } from "@mantine/hooks";
import { DEFAULT_MIN_SUBMITTED } from "../utils/evaluation";

/**
 * How the lists of models are filtered and sorted: [options, setOption].
 * Kept for the browser session, and shared by the model selector and the
 * evaluation.
 */
export const useModelListOptions = () => {
  const [options, setOptions] = useSessionStorage({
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
  return [
    options,
    (key, value) => setOptions((current) => ({ ...current, [key]: value })),
  ];
};
