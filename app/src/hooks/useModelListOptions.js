import { useSessionStorage } from "@mantine/hooks";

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
      minSubmitted: "0",
    },
    getInitialValueInEffect: false,
  });
  return [
    options,
    (key, value) => setOptions((current) => ({ ...current, [key]: value })),
  ];
};
