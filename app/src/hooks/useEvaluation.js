import { useSearchParams } from "react-router-dom";
import { useView } from "./useView";

// The forecast pages whose models are scored (scripts/evaluation_scores.py)
const EVALUATED_VIEWS = new Set([
  "flu_forecasts",
  "rsv_forecasts",
  "covid_forecasts",
  "metrocast_forecasts",
]);
const SHOWN = ["table", "time", "heatmap"];

/**
 * The forecast pages' evaluation, in place of the chart when the address has
 * `eval`. Its settings are in the address too (eval_*), so links keep them.
 */
export const useEvaluation = () => {
  const { viewType } = useView();
  const [params, setParams] = useSearchParams();
  const canEvaluate = EVALUATED_VIEWS.has(viewType);
  const isEvaluation = canEvaluate && params.has("eval");

  return {
    canEvaluate,
    isEvaluation,
    // What is on screen: "table", "time" or "heatmap"
    shown: SHOWN.includes(params.get("eval")) ? params.get("eval") : "table",
    getSetting: (key) => params.get(`eval_${key}`),
    // MetroCast has no national page: its scores start with every place
    isEveryPlace:
      isEvaluation &&
      viewType === "metrocast_forecasts" &&
      params.get("eval_place") !== "one",
    setIsEvaluation: (on) =>
      setParams((current) => {
        const next = new URLSearchParams(current);
        for (const key of [...next.keys()])
          if (key.startsWith("eval")) next.delete(key);
        if (on) next.set("eval", "table");
        return next;
      }),
    show: (value) =>
      setParams(
        (current) => {
          const next = new URLSearchParams(current);
          next.set("eval", value);
          return next;
        },
        { replace: true },
      ),
    // `changes`: null goes back to the default
    updateSettings: (changes) =>
      setParams(
        (current) => {
          const next = new URLSearchParams(current);
          Object.entries(changes).forEach(([key, value]) =>
            value === null
              ? next.delete(`eval_${key}`)
              : next.set(`eval_${key}`, value),
          );
          return next;
        },
        { replace: true },
      ),
  };
};
